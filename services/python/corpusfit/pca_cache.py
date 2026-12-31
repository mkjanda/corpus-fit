"""In-process cache of each corpus's PCA-256 vectors.

Large PCA collections take the top 200 chunks by 256-d cosine before the
full-vector rerank. Loading those 256-d vectors once and scoring them in
Python avoids reading ``chunks.vector_256`` from MariaDB on every question.
The 1024-d (or 1500-d) vectors stay in MariaDB and are read only for the
200 rerank rows.

Britannica corpus 1 is about 133,177 chunks. At 256 float32 values that
matrix is about 140 MB, small enough to keep beside MariaDB on an 8 GB host.
"""

from __future__ import annotations

import json
import logging
import threading
from dataclasses import dataclass

import numpy as np

from corpusfit import BRITANNICA_CORPUS_ID, MANIFOLD_DIM, PCA_CANDIDATE_LIMIT
from corpusfit.fit import FitError, parse_vector
from corpusfit.ingest import VECTOR_BLOB_MAGIC, IngestError, _param, connect

LOGGER = logging.getLogger("corpusfit.pca_cache")

# MariaDB VECTOR values are little-endian IEEE-754 float32.
_VECTOR_256_BYTES = MANIFOLD_DIM * 4
_LOAD_BATCH = 4_096

_lock = threading.RLock()
_generation: dict[int, int] = {}
_corpora: dict[int, "PcaVectorCache"] = {}


@dataclass(frozen=True)
class PcaVectorCache:
    """Fitted chunk ids and their PCA-256 vectors for one corpus."""

    corpus_id: int
    chunk_ids: np.ndarray
    vectors: np.ndarray

    @property
    def chunk_count(self) -> int:
        return int(self.chunk_ids.shape[0])

    @property
    def nbytes(self) -> int:
        return int(self.chunk_ids.nbytes + self.vectors.nbytes)


def parse_manifold_vector(value) -> np.ndarray:
    """Turn a stored ``vector_256`` cell into a 256-d float32 vector.

    MariaDB drivers return ``VECTOR(256)`` as 1,024 raw float32 bytes.
    SQLite tests and ``VEC_ToText`` still supply JSON text. ``CFV1`` blobs
    are accepted for completeness.
    """
    if value is None:
        raise FitError("chunk vector is NULL")
    array: np.ndarray | None = None
    if isinstance(value, (bytes, bytearray, memoryview)):
        raw = bytes(value)
        if len(raw) == _VECTOR_256_BYTES:
            # MariaDB VECTOR(256) is always 1,024 bytes. JSON text is longer.
            array = np.frombuffer(raw, dtype="<f4")
        elif raw.startswith(VECTOR_BLOB_MAGIC):
            payload = raw[len(VECTOR_BLOB_MAGIC) :]
            if len(payload) != _VECTOR_256_BYTES:
                raise FitError("binary chunk vector has an invalid byte length")
            array = np.frombuffer(payload, dtype="<f4")
        else:
            value = raw.decode("utf-8")
    if array is None:
        array = parse_vector(value, MANIFOLD_DIM).astype(np.float32, copy=False)
    vector = np.array(array, dtype=np.float32, copy=True).reshape(-1)
    if vector.shape != (MANIFOLD_DIM,):
        raise FitError(
            f"chunk vector has {vector.shape[0]} dimensions; expected {MANIFOLD_DIM}"
        )
    if not np.all(np.isfinite(vector)):
        raise FitError("chunk vector contains NaN or infinite values")
    return vector


def _generation_of(corpus_id: int) -> int:
    return int(_generation.get(int(corpus_id), 0))


def drop_pca_vector_cache(corpus_id: int | None = None) -> None:
    """Forget cached PCA-256 vectors for one corpus, or for every corpus."""
    with _lock:
        if corpus_id is None:
            ids = list(_corpora)
            _corpora.clear()
            for cid in ids:
                _generation[cid] = _generation_of(cid) + 1
            return
        cid = int(corpus_id)
        _corpora.pop(cid, None)
        _generation[cid] = _generation_of(cid) + 1


def pca_vector_cache_info() -> dict[int, dict[str, int]]:
    """Return chunk counts and resident bytes for each cached corpus."""
    with _lock:
        return {
            corpus_id: {"chunk_count": entry.chunk_count, "bytes": entry.nbytes}
            for corpus_id, entry in _corpora.items()
        }


def load_corpus_pca_vectors(conn, corpus_id: int) -> PcaVectorCache:
    """Read every fitted 256-d vector of ``corpus_id`` into float32 arrays."""
    mark = _param(conn)
    sql = (
        "SELECT chunks.id, chunks.vector_256 "
        "FROM chunks "
        "INNER JOIN documents ON documents.id = chunks.document_id "
        f"WHERE documents.corpus_id = {mark} "
        "AND chunks.vector_256 IS NOT NULL "
        "ORDER BY chunks.id"
    )
    id_blocks: list[np.ndarray] = []
    vector_blocks: list[np.ndarray] = []
    with conn.cursor() as cursor:
        cursor.execute(sql, (corpus_id,))
        while True:
            fetchmany = getattr(cursor, "fetchmany", None)
            rows = fetchmany(_LOAD_BATCH) if callable(fetchmany) else cursor.fetchall()
            if not rows:
                break
            ids = np.empty(len(rows), dtype=np.int64)
            block = np.empty((len(rows), MANIFOLD_DIM), dtype=np.float32)
            for index, (chunk_id, raw) in enumerate(rows):
                ids[index] = int(chunk_id)
                try:
                    block[index] = parse_manifold_vector(raw)
                except (FitError, UnicodeDecodeError, ValueError, json.JSONDecodeError) as exc:
                    from corpusfit.retrieve import RetrieveError

                    raise RetrieveError(str(exc)) from exc
            id_blocks.append(ids)
            vector_blocks.append(block)
            if not callable(fetchmany):
                break
    if not id_blocks:
        from corpusfit.retrieve import RetrieveError

        raise RetrieveError(
            f"corpus {corpus_id} has no chunks with vector_256; "
            "train the collection encoder before retrieval"
        )
    return PcaVectorCache(
        corpus_id=int(corpus_id),
        chunk_ids=np.concatenate(id_blocks),
        vectors=np.vstack(vector_blocks),
    )


def get_pca_vector_cache(conn, corpus_id: int) -> PcaVectorCache:
    """Return the cached PCA-256 matrix for ``corpus_id``, loading it once."""
    cid = int(corpus_id)
    with _lock:
        cached = _corpora.get(cid)
        if cached is not None:
            return cached
        started = _generation_of(cid)
    loaded = load_corpus_pca_vectors(conn, cid)
    with _lock:
        cached = _corpora.get(cid)
        if cached is not None:
            return cached
        if _generation_of(cid) == started:
            _corpora[cid] = loaded
            LOGGER.info(
                "cached PCA-256 vectors for corpus %s: %s chunks, %s bytes",
                cid,
                loaded.chunk_count,
                loaded.nbytes,
            )
        return loaded


def refresh_pca_vector_cache(corpus_id: int, connection=None) -> PcaVectorCache | None:
    """Drop and reload one corpus. Failures leave the cache empty."""
    drop_pca_vector_cache(corpus_id)
    owns_connection = connection is None
    conn = connection
    try:
        if conn is None:
            conn = connect()
        return get_pca_vector_cache(conn, corpus_id)
    except (FitError, IngestError, Exception) as exc:
        LOGGER.warning("could not refresh PCA-256 cache for corpus %s: %s", corpus_id, exc)
        drop_pca_vector_cache(corpus_id)
        return None
    finally:
        if owns_connection and conn is not None:
            conn.close()


def preload_britannica_pca_cache(connection=None) -> PcaVectorCache | None:
    """Load corpus 1 PCA-256 vectors when the Python service starts."""
    return refresh_pca_vector_cache(BRITANNICA_CORPUS_ID, connection=connection)


def _usable_query_rows(question_vectors: np.ndarray) -> np.ndarray:
    queries = np.asarray(question_vectors, dtype=np.float32)
    if queries.ndim == 1:
        queries = queries.reshape(1, -1)
    if queries.ndim != 2 or queries.shape[0] == 0:
        from corpusfit.retrieve import RetrieveError

        raise RetrieveError("question vectors must be a non-empty matrix")
    if queries.shape[1] != MANIFOLD_DIM:
        from corpusfit.retrieve import RetrieveError

        raise RetrieveError(f"question 256-d vectors must have width {MANIFOLD_DIM}")
    kept: list[np.ndarray] = []
    for row in queries:
        norm = float(np.linalg.norm(row.astype(np.float64)))
        if norm == 0.0 or not np.isfinite(norm):
            continue
        kept.append(row)
    if not kept:
        return np.empty((0, MANIFOLD_DIM), dtype=np.float32)
    return np.vstack(kept)


def score_pca_vectors(
    vectors: np.ndarray, question_vectors: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Best 256-d cosine of each corpus row against any usable question chunk.

    Query coordinates are cast to float32 first, matching MariaDB
    ``VEC_FromText``. A zero or non-finite corpus vector is marked undefined
    so it sorts after every defined cosine, matching ``COALESCE(distance, 3)``.
    """
    queries = _usable_query_rows(question_vectors)
    corpus = np.asarray(vectors, dtype=np.float32)
    if corpus.ndim != 2 or corpus.shape[1] != MANIFOLD_DIM:
        from corpusfit.retrieve import RetrieveError

        raise RetrieveError(f"corpus manifold vectors must have shape (N, {MANIFOLD_DIM})")
    n = int(corpus.shape[0])
    scores = np.full(n, -np.inf, dtype=np.float64)
    defined = np.zeros(n, dtype=bool)
    if n == 0 or queries.shape[0] == 0:
        return scores, defined

    corpus64 = corpus.astype(np.float64, copy=False)
    query64 = queries.astype(np.float64, copy=False)
    corpus_norms = np.sqrt(np.einsum("ij,ij->i", corpus64, corpus64))
    query_norms = np.sqrt(np.einsum("ij,ij->i", query64, query64))
    corpus_ok = np.isfinite(corpus_norms) & (corpus_norms != 0.0)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        dots = corpus64 @ query64.T
        denom = corpus_norms[:, None] * query_norms[None, :]
        valid = corpus_ok[:, None] & np.isfinite(denom) & (denom != 0.0)
        cosine = np.zeros_like(dots, dtype=np.float64)
        np.divide(dots, denom, out=cosine, where=valid)
        cosine = np.clip(cosine, -1.0, 1.0)
        cosine[~valid] = -np.inf
        best = cosine.max(axis=1)
    defined = np.isfinite(best)
    scores[defined] = best[defined]
    # MariaDB reports an exact self-match as distance 0. Snap float64 cosine
    # values that are indistinguishable from the bounds so ties break by id.
    scores[defined & (scores >= 1.0 - 1e-12)] = 1.0
    scores[defined & (scores <= -1.0 + 1e-12)] = -1.0
    return scores, defined


def top_cached_pca_candidates(
    cache: PcaVectorCache,
    question_vectors: np.ndarray,
    limit: int = PCA_CANDIDATE_LIMIT,
) -> list[tuple[int, float]]:
    """Return the ``limit`` closest cached chunks, ordered like the MariaDB query.

    Ordering is best cosine descending, then chunk id ascending. Undefined
    distances sort last.
    """
    if limit < 1:
        return []
    queries = _usable_query_rows(question_vectors)
    if queries.shape[0] == 0 or cache.chunk_count == 0:
        return []
    scores, defined = score_pca_vectors(cache.vectors, queries)
    # Undefined rows use +inf distance so they sort after cosine -1 (distance 2).
    distance = np.where(defined, 1.0 - scores, 3.0)
    order = np.lexsort((cache.chunk_ids, distance))
    take = min(int(limit), int(order.shape[0]))
    kept: list[tuple[int, float]] = []
    for row in order[:take].tolist():
        chunk_id = int(cache.chunk_ids[row])
        score = float(scores[row]) if defined[row] else 0.0
        kept.append((chunk_id, score))
    return kept
