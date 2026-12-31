"""Question retrieval against one fitted corpus.

Given a question and a ``corpus_id``, retrieval chunks the question with the
Markdown chunker used for documents, embeds every question chunk with the
active embedding provider (Voyage or local Qwen), and projects those
embeddings through ``{corpus_id}.npz``.

With a PCA-256 projection:

- **More than 10,000 chunks**: take the 200 chunks closest to the question by
  PCA-256 cosine, scored from vectors kept in the Python process, then rerank
  them by full-vector cosine.
- **10,000 chunks or fewer**: search every full vector directly and exactly.

Both paths keep the top hits chosen by ``keep_count_from_dropoff``.

A collection still fitted with a legacy autoencoder keeps the previous
cascade until it is refit: above 10,000 chunks, 32-d (cosine >= 0.90) ->
256-d (cosine >= 0.75) -> full vectors, falling back to 256-d (>= 0.45)
when the 32-d stage is unavailable; at or below 10,000 chunks, 256-d
(cosine >= 0.45) -> full vectors.

Collections are never mixed: the encoder files and MariaDB rows all belong to
the single ``corpus_id`` the caller names. Stored vector columns are read and
never written. Language-model answering is out of scope; this module returns
the ranked passages.

CLI, from ``services/python``::

    python -m corpusfit.retrieve --corpus-id 1 --question "What is a piston?"
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np

from corpusfit import (
    BRITANNICA_CORPUS_ID,
    BRITANNICA_CORPUS_LABEL,
    COARSE_DIM,
    EMBEDDING_DIM,
    LARGE_CORPUS_CHUNK_THRESHOLD,
    MANIFOLD_DIM,
    PCA_CANDIDATE_LIMIT,
)
from corpusfit.chunk import (
    DEFAULT_MAX_TOKENS,
    DEFAULT_OVERLAP_RATIO,
    MarkdownChunk,
    chunk_markdown,
)
from corpusfit.device import max_cosine_against_matrix
from corpusfit.embed import active_embed_texts
from corpusfit.envfile import env_setting
from corpusfit.fit import (
    FitError,
    _is_missing_vector_full_error,
    encoder_dir,
    parse_vector,
)
from corpusfit.ingest import IngestError, _param, connect
from corpusfit.pca_cache import (
    get_pca_vector_cache,
    top_cached_pca_candidates,
)
from corpusfit.metrics import (
    finalize_retrieval_stats,
    full_score_stats,
    format_retrieval_stats,
    new_retrieval_stats,
    ranking_stats,
    safely,
    stats_of,
    timed,
)
from corpusfit.project import (
    encoder_input_dim,
    encoder_is_pca,
    encoder_output_dim,
    encoder_path,
    load_encoder,
    project_vectors,
    stepdown_encoder_path,
)
from corpusfit.qwen_embed import EmbeddingError

LOGGER = logging.getLogger("corpusfit.retrieve")


def embed_texts(texts: Sequence[str]) -> list[list[float]]:
    """Embed question chunks with the active provider using ``input_type='query'``."""
    return active_embed_texts(texts, input_type="query")


# Above this corpus size, PCA-256 retrieval uses the top-k candidate stage and
# the legacy cascade activates its 32-d stage.
TIERED_CHUNK_THRESHOLD = LARGE_CORPUS_CHUNK_THRESHOLD

PCA_RETRIEVAL_PATH = "pca256->full"
EXACT_RETRIEVAL_PATH = "full"

# 3-stage cascade cosine thresholds (used when corpus chunk_count > 10,000).
COARSE_COSINE_MIN = 0.90           # 32-d stage: cosine >= 0.90 (VEC_DISTANCE_COSINE <= 0.10)
TIERED_MANIFOLD_COSINE_MIN = 0.75  # 256-d stage: cosine >= 0.75 (VEC_DISTANCE_COSINE <= 0.25)

# 2-stage manifold cosine threshold (used when corpus chunk_count <= 10,000 or fallback).
MANIFOLD_COSINE_MIN = 0.45         # 256-d stage: cosine >= 0.45 (VEC_DISTANCE_COSINE <= 0.55)

# Tolerance for binary floating-point rounding at exact inclusive boundaries
# (e.g. 1.0 - 0.55 == 0.44999999999999996 in IEEE-754 float64).
COSINE_BOUNDARY_EPS = 1e-12

# Batch size for SQL ``WHERE chunks.id IN (...)`` queries so large candidate
# sets stay safely below MariaDB packet and placeholder limits.
SQL_ID_BATCH_SIZE = 5_000

# After full-vector re-ranking, return at least this many hits when that many
# candidates survived the 256-d filter, and never more than MAX_KEEP.
MIN_KEEP = 5
MAX_KEEP = 8

_SERVICE_ROOT = Path(__file__).resolve().parents[1]


def _env_int(name: str, default: int, *, minimum: int = 0) -> int:
    raw = env_setting(name, "")
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        return default
    return value if value >= minimum else default


def _env_float(
    name: str,
    default: float,
    *,
    minimum: float = -1.0,
    maximum: float = 1.0,
) -> float:
    raw = env_setting(name, "")
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        return default
    if not np.isfinite(value) or value < minimum or value > maximum:
        return default
    return value


def default_tiered_chunk_threshold() -> int:
    return _env_int("CORPUSFIT_TIERED_CHUNK_THRESHOLD", TIERED_CHUNK_THRESHOLD, minimum=0)


def default_coarse_cosine_min() -> float:
    return _env_float("CORPUSFIT_COARSE_COSINE_MIN", COARSE_COSINE_MIN)


def default_tiered_manifold_cosine_min() -> float:
    return _env_float("CORPUSFIT_TIERED_MANIFOLD_COSINE_MIN", TIERED_MANIFOLD_COSINE_MIN)


def default_manifold_cosine_min() -> float:
    return _env_float("CORPUSFIT_MANIFOLD_COSINE_MIN", MANIFOLD_COSINE_MIN)


class RetrieveError(RuntimeError):
    """Raised when a question cannot be retrieved against a corpus."""


class UnauthorizedCorpusError(RetrieveError):
    """Raised when a caller attempts to query a corpus they are not authorized to access."""


@dataclass(frozen=True)
class QuestionChunk:
    """One question slice after the same token chunking documents receive.

    ``body``, ``start_char`` (also ``offset``), ``end_char``, and ``index``
    come from ``chunk_markdown`` (default 128 tokens with 25% overlap,
    matching the Narrative preset).
    ``vector_1500`` is the active full-dimension query embedding (1024-d
    Voyage, 1500-d Qwen, etc.). ``vector_256`` is that embedding projected
    through ``{corpus_id}.npz`` onto the 256-d manifold. ``vector_32`` is
    populated when the 3-stage 32-d cascade runs (projected from
    ``vector_256`` through ``{corpus_id}.32.npz``).
    """

    body: str
    offset: int
    vector_1500: np.ndarray
    vector_256: np.ndarray
    end_char: int = 0
    index: int = 0
    vector_32: np.ndarray | None = None

    @property
    def start_char(self) -> int:
        return self.offset


@dataclass(frozen=True)
class RetrievedChunk:
    """One corpus chunk that survived all active retrieval stages."""

    chunk_id: int
    document_id: int
    body: str
    metadata: dict | None
    # Best 256-d cosine against any question chunk.
    similarity_256: float
    # Best full-vector cosine against any question chunk. Ranking uses this score.
    similarity_1500: float
    # Best 32-d cosine against any question chunk when the 32-d stage ran.
    similarity_32: float | None = None


@dataclass(frozen=True)
class RetrieveResult:
    """Ranked passages for one question against one corpus."""

    corpus_id: int
    question: str
    question_chunks: tuple[QuestionChunk, ...]
    # How many corpus chunks had a stored 256-d vector.
    corpus_chunk_count: int
    # How many of those passed the 256-d manifold filter.
    candidate_count: int
    # How many hits the dropoff rule kept (between MIN_KEEP and MAX_KEEP
    # when enough candidates exist).
    keep_count: int
    hits: tuple[RetrievedChunk, ...]
    # Retrieval path metadata for logging and Developer Log visibility.
    retrieval_path: str = "256d->full"
    coarse_candidate_count: int | None = None
    coarse_threshold: float | None = None
    # None when no cosine cutoff applied (PCA-256 and exact search).
    manifold_threshold: float | None = MANIFOLD_COSINE_MIN
    fallback_reason: str | None = None
    stats: dict = field(default_factory=dict, repr=False, compare=False)


def normalize_question(question: str) -> str:
    """Strip a question and unify newlines the same way ingest does.

    Document Markdown is stored with ``\\n`` line endings. A question typed
    with Windows line endings should chunk the same way an equivalent
    document paragraph would.
    """
    if question is None:
        raise RetrieveError("question is required")
    text = str(question).replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        raise RetrieveError("question is empty")
    return text


def chunk_question(
    question: str,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    *,
    overlap_tokens: int | None = None,
    overlap_ratio: float = DEFAULT_OVERLAP_RATIO,
) -> list[MarkdownChunk]:
    """Split a question with the document chunker.

    ``chunk_markdown`` is the same function ingest uses, with the default
    128-token Narrative window, 25% overlap (32 tokens), and preference for
    paragraph then line boundaries. Most questions fit in one chunk; a long
    multi-paragraph question becomes overlapping chunks, each of which is
    embedded and compared independently.
    """
    cleaned = normalize_question(question)
    chunks = chunk_markdown(
        cleaned,
        max_tokens=max_tokens,
        overlap_tokens=overlap_tokens,
        overlap_ratio=overlap_ratio,
    )
    if not chunks:
        raise RetrieveError("question produced no chunks")
    return chunks


def cosine_similarity(left: np.ndarray, right: np.ndarray) -> float:
    """Cosine of the angle between two vectors, in ``[-1, 1]``.

    Cosine ignores magnitude, so a longer passage embedding is not favoured
    merely for being larger. A zero vector has no direction; its similarity
    to anything is defined as 0 rather than NaN.
    """
    a = np.ravel(np.asarray(left, dtype=np.float64))
    b = np.ravel(np.asarray(right, dtype=np.float64))
    if a.shape != b.shape:
        raise RetrieveError(
            f"cosine similarity needs equal widths; got {a.shape[0]} and {b.shape[0]}"
        )
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0 or not np.isfinite(denom):
        return 0.0
    value = float(np.dot(a, b) / denom)
    # Guard tiny floating-point drift past the mathematical range.
    return float(max(-1.0, min(1.0, value)))


def max_cosine_against_questions(
    corpus_vector: np.ndarray, question_vectors: np.ndarray
) -> float:
    """Best cosine between one corpus vector and any question-chunk vector.

    A multi-chunk question is a small set of queries. A corpus chunk is
    relevant to the question if it matches any of those chunks, so the
    score kept for later ranking is the maximum, not the mean.
    """
    queries = np.asarray(question_vectors, dtype=np.float64)
    if queries.ndim == 1:
        queries = queries.reshape(1, -1)
    if queries.ndim != 2 or queries.shape[0] == 0:
        raise RetrieveError("question vectors must be a non-empty matrix")
    gpu_score = max_cosine_against_matrix(corpus_vector, queries)
    if gpu_score is not None:
        return gpu_score
    best = -1.0
    for row in queries:
        best = max(best, cosine_similarity(corpus_vector, row))
    return best


def _row_norms(matrix: np.ndarray) -> np.ndarray:
    """L2 norm of each row without allocating a matrix-sized temporary."""
    return np.sqrt(np.einsum("ij,ij->i", matrix, matrix))


def batched_max_cosine_against_questions(
    corpus_vectors: np.ndarray, question_vectors: np.ndarray
) -> np.ndarray:
    """Best cosine for every corpus row against any question-chunk vector.

    Batched form of ``max_cosine_against_questions``: one float64 matrix
    multiply scores all ``(N, D)`` corpus rows against all ``(Q, D)`` question
    chunks, and the result is the ``(N,)`` maximum over the question chunks.

    This runs on the CPU with NumPy. The candidates already live in host
    memory, so a single BLAS call avoids copying them to a GPU that the
    answer model may be using.
    """
    queries = np.asarray(question_vectors, dtype=np.float64)
    if queries.ndim == 1:
        queries = queries.reshape(1, -1)
    if queries.ndim != 2 or queries.shape[0] == 0:
        raise RetrieveError("question vectors must be a non-empty matrix")
    corpus = np.asarray(corpus_vectors, dtype=np.float64)
    if corpus.ndim != 2:
        raise RetrieveError("corpus vectors must be a matrix")
    if corpus.shape[1] != queries.shape[1]:
        raise RetrieveError(
            f"cosine similarity needs equal widths; got {corpus.shape[1]} and {queries.shape[1]}"
        )
    if corpus.shape[0] == 0:
        return np.empty(0, dtype=np.float64)

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        scores = corpus @ queries.T
        denom = _row_norms(corpus)[:, None] * _row_norms(queries)[None, :]
        valid = np.isfinite(denom) & (denom != 0.0)
        np.divide(scores, denom, out=scores, where=valid)
        scores[~valid] = 0.0
        np.clip(scores, -1.0, 1.0, out=scores)
    return scores.max(axis=1)


def _refine_top_scores(
    scores: np.ndarray, corpus: np.ndarray, queries: np.ndarray
) -> np.ndarray:
    """Rescore the candidates that decide the result with the scalar cosine.

    A BLAS matrix multiply can round identical rows differently by a few ULPs
    depending on their position. Recomputing the leading candidates one by one
    keeps duplicate chunks tied and matches ``max_cosine_against_questions``
    for every score that ranking and dropoff use.
    """
    window = min(MAX_KEEP + 1, scores.shape[0])
    if window == 0:
        return scores
    cutoff = np.partition(scores, scores.shape[0] - window)[scores.shape[0] - window]
    refined = np.array(scores, dtype=np.float64, copy=True)
    seen: dict[bytes, float] = {}
    for row in np.flatnonzero(scores >= cutoff - COSINE_BOUNDARY_EPS):
        vector = corpus[row]
        key = vector.tobytes()
        score = seen.get(key)
        if score is None:
            score = -1.0
            for query in queries:
                score = max(score, cosine_similarity(vector, query))
            seen[key] = score
        refined[row] = score
    return refined


def keep_count_from_dropoff(
    scores: Sequence[float],
    min_keep: int = MIN_KEEP,
    max_keep: int = MAX_KEEP,
) -> int:
    """Choose how many top 1500-d hits to keep from the similarity dropoff.

    ``scores`` must already be sorted from highest cosine to lowest. The
    caller wants between ``min_keep`` and ``max_keep`` passages when that
    many candidates exist.

    The dropoff slope after the k-th hit is the consecutive difference
    ``scores[k-1] - scores[k]``: how far similarity falls if ranking
    continues one more place. Among the admissible cutoffs
    ``k ∈ {min_keep, ..., min(max_keep, n)}``, this function keeps the k
    whose slope is steepest. A sharp cliff after the sixth hit therefore
    returns 6, while a gradual decline returns 8.

    Ties keep the larger k, so a flat ranking prefers eight passages over
    an early cut. When fewer than ``min_keep`` candidates remain, every
    candidate is kept. When the last candidate is inside the window, the
    slope after that last candidate is treated as 0 because there is no
    further drop to measure.
    """
    if min_keep < 1:
        raise RetrieveError("min_keep must be at least 1")
    if max_keep < min_keep:
        raise RetrieveError("max_keep must be at least min_keep")
    n = len(scores)
    if n == 0:
        return 0
    if n <= min_keep:
        # The assignment still wants the available hits when the 256-d
        # filter left fewer than five survivors.
        return n

    upper = min(max_keep, n)
    best_k = upper
    best_slope = float("-inf")
    # Evaluate every cutoff from min_keep through upper. Rank is 1-based in
    # the comments; the arrays below are 0-based.
    for k in range(min_keep, upper + 1):
        if k < n:
            slope = float(scores[k - 1]) - float(scores[k])
        else:
            # Keeping every remaining candidate inside the window: there is
            # no (k+1)-th score, so the measured dropoff is zero.
            slope = 0.0
        # ``>=`` prefers the larger k on a tie, because k walks upward.
        if slope >= best_slope:
            best_slope = slope
            best_k = k
    return best_k


def _parse_metadata(value) -> dict | None:
    """Turn a chunks.metadata cell into a dict when it is JSON."""
    if value is None:
        return None
    if isinstance(value, dict):
        return value
    if isinstance(value, (bytes, bytearray)):
        value = value.decode("utf-8")
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            return None
        return parsed if isinstance(parsed, dict) else None
    return None


def cosine_similarity_from_distance(distance: float) -> float:
    """Convert MariaDB ``VEC_DISTANCE_COSINE`` (``1 - cosine``) to cosine similarity."""
    return float(max(-1.0, min(1.0, 1.0 - float(distance))))


def cosine_meets_threshold(score: float, threshold: float) -> bool:
    """Return True when ``score >= threshold`` allowing IEEE-754 ULP rounding."""
    return float(score) + COSINE_BOUNDARY_EPS >= float(threshold)


def _is_missing_column_error(exc: Exception, column: str) -> bool:
    message = str(exc).lower()
    return column in message and (
        "unknown column" in message
        or "no such column" in message
        or "does not exist" in message
    )


def _is_missing_vector_32_error(exc: Exception) -> bool:
    # ``vector_32_present`` contains the text ``vector_32``; keep that miss separate.
    if _is_missing_column_error(exc, "vector_32_present"):
        return False
    return _is_missing_column_error(exc, "vector_32")


def _is_missing_presence_error(exc: Exception) -> bool:
    return _is_missing_column_error(exc, "vector_256_present") or _is_missing_column_error(
        exc, "vector_32_present"
    )


def _count_row(row, has_vector_32: bool) -> tuple[int, int, bool]:
    if not row:
        return 0, 0, has_vector_32
    total_256 = int(row[0] or 0)
    if not has_vector_32 or len(row) < 2:
        return total_256, 0, has_vector_32
    return total_256, int(row[1] or 0), True


def count_corpus_chunks(conn, corpus_id: int) -> tuple[int, int, bool]:
    """Return ``(count_with_vector_256, count_with_vector_32, has_vector_32_column)``.

    Counts chunks belonging to ``corpus_id`` that have a populated ``vector_256``,
    and how many of those also have a populated ``vector_32``. The preferred
    query reads those flags from the covering ``chunks_document_present`` index
    so a question does not open clustered rows. Rows with NULL ``vector_256``
    stay excluded, and the ``vector_32`` total stays limited to rows that also
    have ``vector_256``. Falls back to the clustered NULL checks when the
    presence columns are absent, and to a 256-d-only count when
    ``chunks.vector_32`` has not been added.
    """
    mark = _param(conn)
    corpus_chunks = (
        "FROM chunks "
        "INNER JOIN documents ON documents.id = chunks.document_id "
        f"WHERE documents.corpus_id = {mark} "
    )
    presence_sql = (
        "SELECT COUNT(*), COALESCE(SUM(chunks.vector_32_present), 0) "
        + corpus_chunks
        + "AND chunks.vector_256_present = 1"
    )
    clustered_sql = (
        "SELECT COUNT(*), SUM(chunks.vector_32 IS NOT NULL) "
        + corpus_chunks
        + "AND chunks.vector_256 IS NOT NULL"
    )
    clustered_sql_256 = (
        "SELECT COUNT(*) " + corpus_chunks + "AND chunks.vector_256 IS NOT NULL"
    )

    def run(cursor, sql: str):
        cursor.execute(sql, (corpus_id,))
        return cursor.fetchone()

    with conn.cursor() as cursor:
        try:
            return _count_row(run(cursor, presence_sql), True)
        except Exception as exc:
            if not _is_missing_presence_error(exc):
                raise
        try:
            return _count_row(run(cursor, clustered_sql), True)
        except Exception as clustered_exc:
            if not _is_missing_vector_32_error(clustered_exc):
                raise
            return _count_row(run(cursor, clustered_sql_256), False)


def _vector_json_payloads(matrix: np.ndarray) -> list[str]:
    """Format non-zero query vectors as MariaDB ``VEC_FromText`` JSON arrays."""
    queries = np.asarray(matrix, dtype=np.float64)
    if queries.ndim == 1:
        queries = queries.reshape(1, -1)
    payloads: list[str] = []
    for row in queries:
        norm = float(np.linalg.norm(row))
        if norm == 0.0 or not np.isfinite(norm):
            continue
        payloads.append(json.dumps([float(v) for v in row]))
    return payloads


def _build_cosine_distance_sql(
    column: str, query_count: int, mark: str
) -> tuple[str, str]:
    """Build MariaDB ``VEC_DISTANCE_COSINE`` SELECT and WHERE clauses."""
    if query_count == 1:
        dist_expr = f"VEC_DISTANCE_COSINE(chunks.{column}, VEC_FromText({mark}))"
        where_expr = f"VEC_DISTANCE_COSINE(chunks.{column}, VEC_FromText({mark})) <= {mark}"
        return dist_expr, where_expr
    dist_terms = [
        f"VEC_DISTANCE_COSINE(chunks.{column}, VEC_FromText({mark}))"
        for _ in range(query_count)
    ]
    dist_expr = f"LEAST({', '.join(dist_terms)})"
    where_terms = [
        f"VEC_DISTANCE_COSINE(chunks.{column}, VEC_FromText({mark})) <= {mark}"
        for _ in range(query_count)
    ]
    where_expr = f"({' OR '.join(where_terms)})"
    return dist_expr, where_expr


def _converted_query_join(query_count: int, mark: str) -> str:
    """Convert each question vector once in a one-row derived table."""
    columns = ", ".join(
        f"VEC_FromText({mark}) AS q{index}" for index in range(query_count)
    )
    return f"CROSS JOIN (SELECT {columns}) AS query_vec"


def _converted_cosine_distance_sql(column: str, query_count: int) -> str:
    """Distance against query vectors already converted by ``_converted_query_join``."""
    if query_count == 1:
        return f"VEC_DISTANCE_COSINE(chunks.{column}, query_vec.q0)"
    terms = ", ".join(
        f"VEC_DISTANCE_COSINE(chunks.{column}, query_vec.q{index})"
        for index in range(query_count)
    )
    return f"LEAST({terms})"


def filter_corpus_vector_32_sql(
    conn,
    corpus_id: int,
    question_chunks: Sequence[QuestionChunk],
    threshold: float = COARSE_COSINE_MIN,
) -> list[tuple[int, float]]:
    """Stage 1 (32-d): filter ``chunks.vector_32`` by ``cosine >= threshold`` in SQL.

    Uses MariaDB ``VEC_DISTANCE_COSINE(chunks.vector_32, VEC_FromText(?)) <= 1 - threshold``.
    """
    vectors = [chunk.vector_32 for chunk in question_chunks if chunk.vector_32 is not None]
    if len(vectors) != len(question_chunks) or not vectors:
        raise RetrieveError("question chunks are missing 32-d projected vectors")
    query_matrix = np.vstack(vectors)
    if query_matrix.shape[1] != COARSE_DIM:
        raise RetrieveError(f"question 32-d vectors must have width {COARSE_DIM}")
    payloads = _vector_json_payloads(query_matrix)
    if not payloads:
        return []
    mark = _param(conn)
    max_dist = float(1.0 - threshold) + COSINE_BOUNDARY_EPS
    dist_expr, where_expr = _build_cosine_distance_sql("vector_32", len(payloads), mark)
    sql = (
        f"SELECT chunks.id, {dist_expr} AS dist_32 "
        "FROM chunks "
        "INNER JOIN documents ON documents.id = chunks.document_id "
        f"WHERE documents.corpus_id = {mark} "
        "AND chunks.vector_32 IS NOT NULL "
        "AND chunks.vector_256 IS NOT NULL "
        f"AND {where_expr} "
        "ORDER BY chunks.id"
    )
    where_params: list[object] = []
    for payload in payloads:
        where_params.extend([payload, max_dist])
    params = tuple([*payloads, corpus_id, *where_params])
    with conn.cursor() as cursor:
        cursor.execute(sql, params)
        rows = cursor.fetchall()
    kept: list[tuple[int, float]] = []
    for chunk_id, dist in rows:
        if dist is None:
            continue
        score = cosine_similarity_from_distance(float(dist))
        if cosine_meets_threshold(score, threshold):
            kept.append((int(chunk_id), score))
    return kept


def filter_candidates_vector_256_sql(
    conn,
    candidate_ids: Sequence[int],
    question_chunks: Sequence[QuestionChunk],
    threshold: float = TIERED_MANIFOLD_COSINE_MIN,
) -> tuple[list[tuple[int, float]], dict[int, tuple[int, str, dict | None]]]:
    """Stage 2 (256-d): evaluate 32-d survivors against ``chunks.vector_256`` in SQL.

    Uses MariaDB ``VEC_DISTANCE_COSINE(chunks.vector_256, VEC_FromText(?)) <= 1 - threshold``.
    Candidate IDs are queried in batches of ``SQL_ID_BATCH_SIZE``.
    """
    if not candidate_ids:
        return [], {}
    query_matrix = np.vstack([chunk.vector_256 for chunk in question_chunks])
    if query_matrix.shape[1] != MANIFOLD_DIM:
        raise RetrieveError(f"question 256-d vectors must have width {MANIFOLD_DIM}")
    payloads = _vector_json_payloads(query_matrix)
    if not payloads:
        return [], {}
    mark = _param(conn)
    max_dist = float(1.0 - threshold) + COSINE_BOUNDARY_EPS
    dist_expr, where_expr = _build_cosine_distance_sql("vector_256", len(payloads), mark)
    where_params: list[object] = []
    for payload in payloads:
        where_params.extend([payload, max_dist])

    kept: list[tuple[int, float]] = []
    by_id: dict[int, tuple[int, str, dict | None]] = {}
    ordered_ids = [int(cid) for cid in candidate_ids]
    with conn.cursor() as cursor:
        for start in range(0, len(ordered_ids), SQL_ID_BATCH_SIZE):
            batch = ordered_ids[start : start + SQL_ID_BATCH_SIZE]
            placeholders = ", ".join(mark for _ in batch)
            sql = (
                "SELECT chunks.id, chunks.document_id, chunks.body, chunks.metadata, "
                f"{dist_expr} AS dist_256 "
                "FROM chunks "
                f"WHERE chunks.id IN ({placeholders}) "
                "AND chunks.vector_256 IS NOT NULL "
                f"AND {where_expr} "
                "ORDER BY chunks.id"
            )
            params = tuple([*payloads, *batch, *where_params])
            cursor.execute(sql, params)
            rows = cursor.fetchall()
            for chunk_id, document_id, body, metadata, dist in rows:
                if dist is None:
                    continue
                score = cosine_similarity_from_distance(float(dist))
                if cosine_meets_threshold(score, threshold):
                    cid = int(chunk_id)
                    kept.append((cid, score))
                    by_id[cid] = (
                        int(document_id),
                        "" if body is None else str(body),
                        _parse_metadata(metadata),
                    )
    return kept, by_id


def filter_corpus_vector_256_sql(
    conn,
    corpus_id: int,
    question_chunks: Sequence[QuestionChunk],
    threshold: float = MANIFOLD_COSINE_MIN,
) -> tuple[list[tuple[int, float]], dict[int, tuple[int, str, dict | None]]]:
    """Fallback 256-d SQL filter for ``> 10,000``-chunk corpora lacking 32-d vectors."""
    query_matrix = np.vstack([chunk.vector_256 for chunk in question_chunks])
    if query_matrix.shape[1] != MANIFOLD_DIM:
        raise RetrieveError(f"question 256-d vectors must have width {MANIFOLD_DIM}")
    payloads = _vector_json_payloads(query_matrix)
    if not payloads:
        return [], {}
    mark = _param(conn)
    max_dist = float(1.0 - threshold) + COSINE_BOUNDARY_EPS
    dist_expr, where_expr = _build_cosine_distance_sql("vector_256", len(payloads), mark)
    sql = (
        "SELECT chunks.id, chunks.document_id, chunks.body, chunks.metadata, "
        f"{dist_expr} AS dist_256 "
        "FROM chunks "
        "INNER JOIN documents ON documents.id = chunks.document_id "
        f"WHERE documents.corpus_id = {mark} "
        "AND chunks.vector_256 IS NOT NULL "
        f"AND {where_expr} "
        "ORDER BY chunks.id"
    )
    where_params: list[object] = []
    for payload in payloads:
        where_params.extend([payload, max_dist])
    params = tuple([*payloads, corpus_id, *where_params])
    with conn.cursor() as cursor:
        cursor.execute(sql, params)
        rows = cursor.fetchall()
    kept: list[tuple[int, float]] = []
    by_id: dict[int, tuple[int, str, dict | None]] = {}
    for chunk_id, document_id, body, metadata, dist in rows:
        if dist is None:
            continue
        score = cosine_similarity_from_distance(float(dist))
        if cosine_meets_threshold(score, threshold):
            cid = int(chunk_id)
            kept.append((cid, score))
            by_id[cid] = (
                int(document_id),
                "" if body is None else str(body),
                _parse_metadata(metadata),
            )
    return kept, by_id


_UNDEFINED_DISTANCE = 3.0


def top_corpus_vector_256_sql(
    conn,
    corpus_id: int,
    question_chunks: Sequence[QuestionChunk],
    limit: int = PCA_CANDIDATE_LIMIT,
) -> tuple[list[tuple[int, float]], dict[int, tuple[int, str, dict | None]]]:
    """Return the ``limit`` chunks closest to the question by 256-d cosine.

    No cosine cutoff applies. Chunks are ordered by their best cosine against
    any question chunk, with chunk id breaking ties. Rows with an undefined
    distance sort last.
    """
    query_matrix = np.vstack([chunk.vector_256 for chunk in question_chunks])
    if query_matrix.shape[1] != MANIFOLD_DIM:
        raise RetrieveError(f"question 256-d vectors must have width {MANIFOLD_DIM}")
    payloads = _vector_json_payloads(query_matrix)
    if not payloads:
        return [], {}
    mark = _param(conn)
    dist_expr = _converted_cosine_distance_sql("vector_256", len(payloads))
    sql = (
        "SELECT chunks.id, chunks.document_id, chunks.body, chunks.metadata, "
        f"COALESCE({dist_expr}, {_UNDEFINED_DISTANCE}) AS dist_256 "
        "FROM chunks "
        "INNER JOIN documents ON documents.id = chunks.document_id "
        f"{_converted_query_join(len(payloads), mark)} "
        f"WHERE documents.corpus_id = {mark} "
        "AND chunks.vector_256 IS NOT NULL "
        f"ORDER BY dist_256, chunks.id LIMIT {mark}"
    )
    with conn.cursor() as cursor:
        cursor.execute(sql, (*payloads, corpus_id, int(limit)))
        rows = cursor.fetchall()
    kept: list[tuple[int, float]] = []
    by_id: dict[int, tuple[int, str, dict | None]] = {}
    for chunk_id, document_id, body, metadata, dist in rows:
        cid = int(chunk_id)
        valid = (
            dist is not None
            and np.isfinite(float(dist))
            and float(dist) < _UNDEFINED_DISTANCE
        )
        score = cosine_similarity_from_distance(float(dist)) if valid else 0.0
        kept.append((cid, score))
        by_id[cid] = (
            int(document_id),
            "" if body is None else str(body),
            _parse_metadata(metadata),
        )
    return kept, by_id


def load_chunk_passages(
    conn, chunk_ids: Sequence[int]
) -> dict[int, tuple[int, str, dict | None]]:
    """Read document id, body, and metadata for the PCA candidate ids."""
    if not chunk_ids:
        return {}
    mark = _param(conn)
    ordered_ids = [int(chunk_id) for chunk_id in chunk_ids]
    found: dict[int, tuple[int, str, dict | None]] = {}
    with conn.cursor() as cursor:
        for start in range(0, len(ordered_ids), SQL_ID_BATCH_SIZE):
            batch = ordered_ids[start : start + SQL_ID_BATCH_SIZE]
            placeholders = ", ".join(mark for _ in batch)
            sql = (
                "SELECT chunks.id, chunks.document_id, chunks.body, chunks.metadata "
                "FROM chunks "
                f"WHERE chunks.id IN ({placeholders}) "
                "ORDER BY chunks.id"
            )
            cursor.execute(sql, tuple(batch))
            for chunk_id, document_id, body, metadata in cursor.fetchall():
                found[int(chunk_id)] = (
                    int(document_id),
                    "" if body is None else str(body),
                    _parse_metadata(metadata),
                )
    missing = [cid for cid in ordered_ids if cid not in found]
    if missing:
        raise RetrieveError(
            "candidate chunks are missing passage text: "
            + ", ".join(str(chunk_id) for chunk_id in missing)
        )
    return found


def top_corpus_vector_256(
    conn,
    corpus_id: int,
    question_chunks: Sequence[QuestionChunk],
    limit: int = PCA_CANDIDATE_LIMIT,
) -> tuple[list[tuple[int, float]], dict[int, tuple[int, str, dict | None]]]:
    """Return the ``limit`` chunks closest to the question by cached PCA-256 cosine.

    The 256-d matrix is loaded once per corpus and reused. Passage text is
    still read from MariaDB for the surviving ids. Ranking matches
    ``top_corpus_vector_256_sql``.
    """
    query_matrix = np.vstack([chunk.vector_256 for chunk in question_chunks])
    cache = get_pca_vector_cache(conn, corpus_id)
    kept = top_cached_pca_candidates(cache, query_matrix, limit=limit)
    if not kept:
        return [], {}
    by_id = load_chunk_passages(conn, [chunk_id for chunk_id, _score in kept])
    return kept, by_id


def load_corpus_chunks(
    conn, corpus_id: int
) -> tuple[list[int], dict[int, tuple[int, str, dict | None]]]:
    """Read the fitted chunk ids of ``corpus_id`` and their passage text."""
    mark = _param(conn)
    sql = (
        "SELECT chunks.id, chunks.document_id, chunks.body, chunks.metadata "
        "FROM chunks "
        "INNER JOIN documents ON documents.id = chunks.document_id "
        f"WHERE documents.corpus_id = {mark} "
        "AND chunks.vector_256 IS NOT NULL "
        "ORDER BY chunks.id"
    )
    with conn.cursor() as cursor:
        cursor.execute(sql, (corpus_id,))
        rows = cursor.fetchall()
    if not rows:
        raise RetrieveError(
            f"corpus {corpus_id} has no chunks with vector_256; "
            "train the collection encoder before retrieval"
        )
    ids = [int(row[0]) for row in rows]
    by_id = {
        int(chunk_id): (
            int(document_id),
            "" if body is None else str(body),
            _parse_metadata(metadata),
        )
        for chunk_id, document_id, body, metadata in rows
    }
    return ids, by_id


def load_corpus_vector_256(
    conn, corpus_id: int
) -> tuple[list[int], list[int], list[str], list[dict | None], np.ndarray]:
    """Read stored 256-d vectors for every chunk that belongs to ``corpus_id``.

    Chunks join to a corpus through ``documents``. Rows whose ``vector_256``
    is still NULL are skipped: the collection has to be fitted before it can
    be searched on the manifold. Returns parallel lists of chunk id,
    document id, body, metadata, and a matrix of shape ``(N, 256)``.
    """
    mark = _param(conn)
    sql = (
        "SELECT chunks.id, chunks.document_id, chunks.body, chunks.metadata, "
        "VEC_ToText(chunks.vector_256) "
        "FROM chunks "
        "INNER JOIN documents ON documents.id = chunks.document_id "
        f"WHERE documents.corpus_id = {mark} "
        "AND chunks.vector_256 IS NOT NULL "
        "ORDER BY chunks.id"
    )
    with conn.cursor() as cursor:
        cursor.execute(sql, (corpus_id,))
        rows = cursor.fetchall()
    if not rows:
        raise RetrieveError(
            f"corpus {corpus_id} has no chunks with vector_256; "
            "train the collection encoder before retrieval"
        )
    chunk_ids: list[int] = []
    document_ids: list[int] = []
    bodies: list[str] = []
    metadata_rows: list[dict | None] = []
    vectors: list[np.ndarray] = []
    for chunk_id, document_id, body, metadata, raw in rows:
        chunk_ids.append(int(chunk_id))
        document_ids.append(int(document_id))
        bodies.append("" if body is None else str(body))
        metadata_rows.append(_parse_metadata(metadata))
        try:
            vectors.append(parse_vector(raw, MANIFOLD_DIM))
        except FitError as exc:
            raise RetrieveError(str(exc)) from exc
    return chunk_ids, document_ids, bodies, metadata_rows, np.vstack(vectors)


def load_chunk_vectors_1500(
    conn,
    chunk_ids: Sequence[int],
    *,
    expected_dim: int | None = None,
) -> dict[int, np.ndarray]:
    """Read full-dimension embeddings for the candidate ids that survived earlier stages.

    Reads ``chunks.vector_full`` when present and falls back to
    ``chunks.vector_1500`` so both Voyage (e.g. 1024-d/2048-d) and legacy
    1500-d corpora re-rank cleanly. Only the filtered ids are requested, in
    batches of ``SQL_ID_BATCH_SIZE``.
    """
    if not chunk_ids:
        return {}
    mark = _param(conn)
    ordered_ids = [int(chunk_id) for chunk_id in chunk_ids]
    found: dict[int, np.ndarray] = {}
    resolved_dim = expected_dim
    use_legacy = False
    with conn.cursor() as cursor:
        for start in range(0, len(ordered_ids), SQL_ID_BATCH_SIZE):
            batch = ordered_ids[start : start + SQL_ID_BATCH_SIZE]
            placeholders = ", ".join(mark for _ in batch)
            sql = (
                "SELECT chunks.id, COALESCE(chunks.vector_full, VEC_ToText(chunks.vector_1500)) "
                "FROM chunks "
                f"WHERE chunks.id IN ({placeholders}) "
                "AND (chunks.vector_full IS NOT NULL OR chunks.vector_1500 IS NOT NULL) "
                "ORDER BY chunks.id"
            )
            legacy_sql = (
                "SELECT chunks.id, VEC_ToText(chunks.vector_1500) "
                "FROM chunks "
                f"WHERE chunks.id IN ({placeholders}) "
                "AND chunks.vector_1500 IS NOT NULL "
                "ORDER BY chunks.id"
            )
            params = tuple(batch)
            if use_legacy:
                cursor.execute(legacy_sql, params)
            else:
                try:
                    cursor.execute(sql, params)
                except Exception as exc:
                    if not _is_missing_vector_full_error(exc):
                        raise
                    use_legacy = True
                    cursor.execute(legacy_sql, params)
            rows = cursor.fetchall()
            for chunk_id, raw in rows:
                try:
                    parsed = parse_vector(raw, resolved_dim)
                except FitError as exc:
                    raise RetrieveError(str(exc)) from exc
                if resolved_dim is None:
                    resolved_dim = int(parsed.shape[0])
                found[int(chunk_id)] = parsed
    missing = [cid for cid in ordered_ids if cid not in found]
    if missing:
        raise RetrieveError(
            "candidate chunks are missing full embeddings: "
            + ", ".join(str(chunk_id) for chunk_id in missing)
        )
    return found


def embed_and_project_question(
    chunks: Sequence[MarkdownChunk],
    encoder_file: Path,
    embed_fn=None,
    stats: dict | None = None,
) -> list[QuestionChunk]:
    """Embed question chunks with the active provider and project them to 256-d.

    Projection uses the saved encoder for this corpus, matching the full
    embedding dimension stored when that collection was trained.
    """
    if not chunks:
        raise RetrieveError("question produced no chunks")
    encoder_file = Path(encoder_file)
    if not encoder_file.is_file():
        raise RetrieveError(f"no encoder at {encoder_file}")
    try:
        expected_dim = encoder_input_dim(encoder_file)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        raise RetrieveError(str(exc)) from exc
    embedder = embed_fn or embed_texts
    try:
        with timed(stats, "embed"):
            raw_vectors = embedder([chunk.body for chunk in chunks])
    except EmbeddingError as exc:
        raise RetrieveError(str(exc)) from exc
    matrix_1500 = np.asarray(raw_vectors, dtype=np.float64)
    if matrix_1500.shape != (len(chunks), expected_dim):
        raise RetrieveError(
            f"Embedding provider returned shape {matrix_1500.shape}; "
            f"expected ({len(chunks)}, {expected_dim}) to match this collection's saved encoder"
        )
    try:
        with timed(stats, "project_256"):
            matrix_256 = project_vectors(encoder_file, matrix_1500)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        raise RetrieveError(str(exc)) from exc
    if matrix_256.shape != (len(chunks), MANIFOLD_DIM):
        raise RetrieveError("encoder projection is not 256-dimensional")
    if stats is not None:
        stats["question_nonzero_256_units"] = float(
            np.count_nonzero(matrix_256, axis=1).mean()
        )
    projected: list[QuestionChunk] = []
    for chunk, vector_1500, vector_256 in zip(chunks, matrix_1500, matrix_256):
        projected.append(
            QuestionChunk(
                body=chunk.body,
                offset=chunk.start_char,
                end_char=chunk.end_char,
                index=chunk.index,
                vector_1500=np.array(vector_1500, copy=True),
                vector_256=np.array(vector_256, copy=True),
            )
        )
    return projected


def project_question_to_32(
    question_chunks: Sequence[QuestionChunk],
    stepdown_encoder_file: Path,
) -> list[QuestionChunk]:
    """Project question 256-d vectors through ``{corpus_id}.32.npz`` to 32-d.

    Reuses ``project_vectors`` -> ``Autoencoder.load_encoder``, preserving the
    stepdown encoder's saved ``normalize_input`` and ``bottleneck_relu`` settings.
    """
    if not question_chunks:
        raise RetrieveError("question produced no chunks")
    stepdown_encoder_file = Path(stepdown_encoder_file)
    if not stepdown_encoder_file.is_file():
        raise RetrieveError(f"no stepdown encoder at {stepdown_encoder_file}")
    try:
        in_dim = encoder_input_dim(stepdown_encoder_file)
        out_dim = encoder_output_dim(stepdown_encoder_file)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        raise RetrieveError(str(exc)) from exc
    if in_dim != MANIFOLD_DIM or out_dim != COARSE_DIM:
        raise RetrieveError(
            f"stepdown encoder {stepdown_encoder_file} has shape {in_dim}->{out_dim}; "
            f"expected {MANIFOLD_DIM}->{COARSE_DIM}"
        )
    matrix_256 = np.vstack([chunk.vector_256 for chunk in question_chunks])
    try:
        matrix_32 = project_vectors(stepdown_encoder_file, matrix_256)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        raise RetrieveError(str(exc)) from exc
    if matrix_32.shape != (len(question_chunks), COARSE_DIM):
        raise RetrieveError(f"stepdown encoder projection is not {COARSE_DIM}-dimensional")
    return [
        QuestionChunk(
            body=chunk.body,
            offset=chunk.offset,
            end_char=chunk.end_char,
            index=chunk.index,
            vector_1500=chunk.vector_1500,
            vector_256=chunk.vector_256,
            vector_32=np.array(vector_32, copy=True),
        )
        for chunk, vector_32 in zip(question_chunks, matrix_32)
    ]


def filter_coarse_candidates(
    question_chunks: Sequence[QuestionChunk],
    chunk_ids: Sequence[int],
    corpus_vectors_32: np.ndarray,
    threshold: float = COARSE_COSINE_MIN,
) -> list[tuple[int, float]]:
    """Keep corpus chunks whose 32-d cosine to the question is ``>= threshold``."""
    if corpus_vectors_32.ndim != 2 or corpus_vectors_32.shape[1] != COARSE_DIM:
        raise RetrieveError(f"corpus coarse vectors must have shape (N, {COARSE_DIM})")
    if len(chunk_ids) != corpus_vectors_32.shape[0]:
        raise RetrieveError("chunk id count does not match 32-d vector count")
    vectors = [chunk.vector_32 for chunk in question_chunks if chunk.vector_32 is not None]
    if len(vectors) != len(question_chunks) or not vectors:
        raise RetrieveError("question chunks are missing 32-d projected vectors")
    question_32 = np.vstack(vectors)
    kept: list[tuple[int, float]] = []
    for chunk_id, vector in zip(chunk_ids, corpus_vectors_32):
        score = max_cosine_against_questions(vector, question_32)
        if cosine_meets_threshold(score, threshold):
            kept.append((int(chunk_id), score))
    return kept


def filter_manifold_candidates(
    question_chunks: Sequence[QuestionChunk],
    chunk_ids: Sequence[int],
    corpus_vectors_256: np.ndarray,
    threshold: float = MANIFOLD_COSINE_MIN,
) -> list[tuple[int, float]]:
    """Keep corpus chunks whose 256-d cosine to the question is ``>= threshold``.

    Comparison is cosine similarity on the 256-d manifold (inclusive boundary,
    matching MariaDB ``VEC_DISTANCE_COSINE <= 1 - threshold``). When the
    question has several chunks, the corpus chunk's score is the best cosine
    against any of those question chunks.
    """
    if corpus_vectors_256.ndim != 2 or corpus_vectors_256.shape[1] != MANIFOLD_DIM:
        raise RetrieveError(f"corpus manifold vectors must have shape (N, {MANIFOLD_DIM})")
    if len(chunk_ids) != corpus_vectors_256.shape[0]:
        raise RetrieveError("chunk id count does not match 256-d vector count")
    question_256 = np.vstack([chunk.vector_256 for chunk in question_chunks])
    kept: list[tuple[int, float]] = []
    for chunk_id, vector in zip(chunk_ids, corpus_vectors_256):
        score = max_cosine_against_questions(vector, question_256)
        if cosine_meets_threshold(score, threshold):
            kept.append((int(chunk_id), score))
    return kept


def _rank_candidates_full(
    conn,
    *,
    corpus_id: int,
    question: str,
    question_chunks: Sequence[QuestionChunk],
    corpus_chunk_count: int,
    candidates_256: Sequence[tuple[int, float]],
    by_id: dict[int, tuple[int, str, dict | None]],
    retrieval_path: str,
    manifold_threshold: float | None,
    exact_encoder_file: Path | None = None,
    coarse_candidate_count: int | None = None,
    coarse_threshold: float | None = None,
    similarity_32_by_id: dict[int, float] | None = None,
    fallback_reason: str | None = None,
    stats: dict | None = None,
) -> RetrieveResult:
    """Score candidates on their full vectors and apply dropoff.

    With ``exact_encoder_file``, the candidates are the whole corpus and the
    256-d scores are computed only for the kept hits, for display.
    """
    if stats is None:
        stats = new_retrieval_stats()
    if not candidates_256:
        stats["empty_reason"] = "no_256d_candidates"
        return RetrieveResult(
            corpus_id=corpus_id,
            question=question,
            question_chunks=tuple(question_chunks),
            corpus_chunk_count=corpus_chunk_count,
            candidate_count=0,
            keep_count=0,
            hits=(),
            retrieval_path=retrieval_path,
            coarse_candidate_count=coarse_candidate_count,
            coarse_threshold=coarse_threshold,
            manifold_threshold=manifold_threshold,
            fallback_reason=fallback_reason,
            stats=stats,
        )

    candidate_ids = [chunk_id for chunk_id, _score in candidates_256]
    question_dim = int(question_chunks[0].vector_1500.shape[0])
    with timed(stats, "load_full"):
        vectors_1500 = load_chunk_vectors_1500(
            conn, candidate_ids, expected_dim=question_dim
        )
        question_1500 = np.vstack([chunk.vector_1500 for chunk in question_chunks])
        candidate_matrix = np.asarray(
            [vectors_1500[chunk_id] for chunk_id in candidate_ids], dtype=np.float64
        )
    del vectors_1500
    with timed(stats, "score_full"):
        scores_1500 = _refine_top_scores(
            batched_max_cosine_against_questions(candidate_matrix, question_1500),
            candidate_matrix,
            question_1500,
        )
        # Highest full-vector cosine first. Chunk id breaks ties so order is stable.
        order = np.lexsort((np.asarray(candidate_ids, dtype=np.int64), -scores_1500))
        keep = keep_count_from_dropoff(scores_1500[order].tolist())
        kept_matrix = candidate_matrix[order[:keep]] if exact_encoder_file is not None else None
        del candidate_matrix
    if exact_encoder_file is not None:
        stats.update(safely("ranking", lambda: full_score_stats(scores_1500, order[:keep]), {}))
        try:
            kept_256 = load_encoder(exact_encoder_file).encode(kept_matrix)
        except (FileNotFoundError, ValueError, RuntimeError) as exc:
            raise RetrieveError(str(exc)) from exc
        question_256 = np.vstack([chunk.vector_256 for chunk in question_chunks])
        scores_256 = batched_max_cosine_against_questions(kept_256, question_256)
        similarity_256 = {
            candidate_ids[row]: float(score) for row, score in zip(order[:keep].tolist(), scores_256)
        }
    else:
        stats.update(
            safely(
                "ranking",
                lambda: ranking_stats(
                    candidate_ids,
                    np.asarray([score for _cid, score in candidates_256], dtype=np.float64),
                    scores_1500,
                    order[:keep],
                    manifold_threshold,
                ),
                {},
            )
        )
        similarity_256 = {chunk_id: score for chunk_id, score in candidates_256}
    kept: list[RetrievedChunk] = []
    for row in order[:keep].tolist():
        chunk_id = candidate_ids[row]
        document_id, body, metadata = by_id[chunk_id]
        kept.append(
            RetrievedChunk(
                chunk_id=chunk_id,
                document_id=document_id,
                body=body,
                metadata=metadata,
                similarity_256=similarity_256[chunk_id],
                similarity_1500=float(scores_1500[row]),
                similarity_32=(
                    similarity_32_by_id.get(chunk_id)
                    if similarity_32_by_id is not None
                    else None
                ),
            )
        )
    hits = tuple(kept)
    return RetrieveResult(
        corpus_id=corpus_id,
        question=question,
        question_chunks=tuple(question_chunks),
        corpus_chunk_count=corpus_chunk_count,
        candidate_count=len(candidates_256),
        keep_count=keep,
        hits=hits,
        retrieval_path=retrieval_path,
        coarse_candidate_count=coarse_candidate_count,
        coarse_threshold=coarse_threshold,
        manifold_threshold=manifold_threshold,
        fallback_reason=fallback_reason,
        stats=stats,
    )


def _retrieve_pca(
    conn,
    *,
    corpus_id: int,
    question: str,
    question_chunks: Sequence[QuestionChunk],
    corpus_chunk_count: int,
    chunk_threshold: int,
    encoder_file: Path,
    stats: dict,
) -> RetrieveResult:
    """PCA-256 retrieval: top-k then full rerank, or exact full-vector search."""
    common = dict(
        corpus_id=corpus_id,
        question=question,
        question_chunks=question_chunks,
        corpus_chunk_count=corpus_chunk_count,
        manifold_threshold=None,
        stats=stats,
    )
    fallback_reason = None
    if corpus_chunk_count > chunk_threshold:
        stats["search_mode"] = "pca256_topk"
        stats["candidate_limit_256"] = PCA_CANDIDATE_LIMIT
        with timed(stats, "topk_256"):
            candidates, by_id = top_corpus_vector_256(
                conn, corpus_id, question_chunks, limit=PCA_CANDIDATE_LIMIT
            )
        if candidates:
            return _rank_candidates_full(
                conn,
                candidates_256=candidates,
                by_id=by_id,
                retrieval_path=PCA_RETRIEVAL_PATH,
                **common,
            )
        # A degenerate projection cannot rank candidates; search exhaustively.
        del stats["candidate_limit_256"]
        fallback_reason = (
            f"corpus {corpus_id} PCA-256 projection produced no candidates; "
            "searching the full vectors exactly"
        )
        LOGGER.warning("%s", fallback_reason)
    stats["search_mode"] = "exact"
    with timed(stats, "load_chunks"):
        ids, by_id = load_corpus_chunks(conn, corpus_id)
    return _rank_candidates_full(
        conn,
        candidates_256=[(chunk_id, 0.0) for chunk_id in ids],
        by_id=by_id,
        retrieval_path=EXACT_RETRIEVAL_PATH,
        exact_encoder_file=encoder_file,
        fallback_reason=fallback_reason,
        **common,
    )


def retrieve(
    question: str,
    corpus_id: int,
    *,
    connection=None,
    encoder_root: Path | None = None,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    overlap_tokens: int | None = None,
    overlap_ratio: float = DEFAULT_OVERLAP_RATIO,
    manifold_threshold: float | None = None,
    tiered_chunk_threshold: int | None = None,
    coarse_threshold: float | None = None,
    tiered_manifold_threshold: float | None = None,
    embed_fn=None,
    encoder_file: Path | None = None,
    stepdown_encoder_file: Path | None = None,
) -> RetrieveResult:
    """Retrieve ranked passages for ``question`` from corpus ``corpus_id``.

    For a PCA-256 projection:

    - ``chunk_count > tiered_chunk_threshold`` (default 10,000):
      top 200 chunks by in-memory PCA-256 cosine -> full-vector ranking.
    - ``chunk_count <= tiered_chunk_threshold``: exact full-vector search.

    ``manifold_threshold``, ``coarse_threshold``, ``tiered_manifold_threshold``,
    and ``stepdown_encoder_file`` apply only to legacy autoencoder collections,
    which keep the previous cascade described in the module docstring.

    Database access is read-only. Collection encoders are loaded from
    ``services/python/var/encoders/{corpus_id}.npz`` (and ``{corpus_id}.32.npz``)
    unless ``encoder_root`` or ``CORPUSFIT_ENCODER_DIR`` overrides that directory.
    """
    if not isinstance(corpus_id, int) or isinstance(corpus_id, bool) or corpus_id < 1:
        raise RetrieveError("corpus_id must be a positive integer")

    resolved_manifold_threshold = (
        float(manifold_threshold)
        if manifold_threshold is not None
        else default_manifold_cosine_min()
    )
    resolved_tiered_chunk_threshold = (
        int(tiered_chunk_threshold)
        if tiered_chunk_threshold is not None
        else default_tiered_chunk_threshold()
    )
    resolved_coarse_threshold = (
        float(coarse_threshold)
        if coarse_threshold is not None
        else default_coarse_cosine_min()
    )
    resolved_tiered_manifold_threshold = (
        float(tiered_manifold_threshold)
        if tiered_manifold_threshold is not None
        else default_tiered_manifold_cosine_min()
    )

    started = time.perf_counter()
    cleaned = normalize_question(question)
    markdown_chunks = chunk_question(
        cleaned,
        max_tokens=max_tokens,
        overlap_tokens=overlap_tokens,
        overlap_ratio=overlap_ratio,
    )
    root = Path(encoder_root) if encoder_root is not None else encoder_dir()
    resolved_encoder = (
        Path(encoder_file) if encoder_file is not None else encoder_path(root, str(corpus_id))
    )
    resolved_stepdown_encoder = (
        Path(stepdown_encoder_file)
        if stepdown_encoder_file is not None
        else stepdown_encoder_path(root, str(corpus_id), COARSE_DIM)
    )
    if corpus_id == BRITANNICA_CORPUS_ID and not resolved_encoder.is_file():
        raise RetrieveError(
            f"{BRITANNICA_CORPUS_LABEL} (corpus #{BRITANNICA_CORPUS_ID}) is not populated "
            f"in this environment yet (missing encoder {resolved_encoder.name} or indexed "
            "passages in corpus #1). Load the Britannica corpus and encoder files to query it."
        )
    try:
        use_pca = encoder_is_pca(resolved_encoder) if resolved_encoder.is_file() else False
    except (OSError, ValueError, EOFError, zipfile.BadZipFile) as exc:
        raise RetrieveError(f"could not read encoder {resolved_encoder.name}: {exc}") from exc
    stats = new_retrieval_stats()
    question_chunks = embed_and_project_question(
        markdown_chunks, resolved_encoder, embed_fn=embed_fn, stats=stats
    )

    owns_connection = connection is None
    conn = connection or connect()
    try:
        with timed(stats, "count_chunks"):
            total_256, total_32, has_vector_32_col = count_corpus_chunks(conn, corpus_id)
        if total_256 == 0:
            if corpus_id == BRITANNICA_CORPUS_ID:
                raise RetrieveError(
                    f"{BRITANNICA_CORPUS_LABEL} (corpus #{BRITANNICA_CORPUS_ID}) has no "
                    "indexed passages in this database yet (0 chunks with vector_256). "
                    "Load the Britannica corpus to query it."
                )
            raise RetrieveError(
                f"corpus {corpus_id} has no chunks with vector_256; "
                "train the collection encoder before retrieval"
            )

        if use_pca:
            result = _retrieve_pca(
                conn,
                corpus_id=corpus_id,
                question=cleaned,
                question_chunks=question_chunks,
                corpus_chunk_count=total_256,
                chunk_threshold=resolved_tiered_chunk_threshold,
                encoder_file=resolved_encoder,
                stats=stats,
            )
            finalize_retrieval_stats(stats, result, started)
            return result

        stats["legacy_autoencoder"] = True
        if total_256 > resolved_tiered_chunk_threshold:
            fallback_reason: str | None = None
            if not resolved_stepdown_encoder.is_file():
                fallback_reason = (
                    f"corpus {corpus_id} has {total_256} chunks "
                    f"(> {resolved_tiered_chunk_threshold}) but stepdown encoder "
                    f"{resolved_stepdown_encoder.name} was not found; falling back to "
                    f"256-d retrieval (>= {resolved_manifold_threshold:.2f})"
                )
            elif not has_vector_32_col:
                fallback_reason = (
                    f"corpus {corpus_id} has {total_256} chunks "
                    f"(> {resolved_tiered_chunk_threshold}) but chunks.vector_32 column is "
                    f"absent; falling back to 256-d retrieval (>= {resolved_manifold_threshold:.2f})"
                )
            elif total_32 == 0:
                fallback_reason = (
                    f"corpus {corpus_id} has {total_256} chunks "
                    f"(> {resolved_tiered_chunk_threshold}) but no chunks have populated "
                    f"vector_32; falling back to 256-d retrieval (>= {resolved_manifold_threshold:.2f})"
                )
            elif total_32 < total_256:
                fallback_reason = (
                    f"corpus {corpus_id} has {total_256} chunks "
                    f"(> {resolved_tiered_chunk_threshold}) but only {total_32} have "
                    f"populated vector_32; falling back to 256-d retrieval "
                    f"(>= {resolved_manifold_threshold:.2f})"
                )

            if fallback_reason is None:
                try:
                    with timed(stats, "project_32"):
                        question_chunks_32 = project_question_to_32(
                            question_chunks, resolved_stepdown_encoder
                        )
                except RetrieveError as exc:
                    fallback_reason = (
                        f"corpus {corpus_id} has {total_256} chunks "
                        f"(> {resolved_tiered_chunk_threshold}) but stepdown encoder "
                        f"{resolved_stepdown_encoder.name} failed ({exc}); falling back to "
                        f"256-d retrieval (>= {resolved_manifold_threshold:.2f})"
                    )
                else:
                    with timed(stats, "filter_32"):
                        coarse_candidates = filter_corpus_vector_32_sql(
                            conn,
                            corpus_id,
                            question_chunks_32,
                            threshold=resolved_coarse_threshold,
                        )
                    coarse_ids = [cid for cid, _score in coarse_candidates]
                    similarity_32_by_id = {cid: score for cid, score in coarse_candidates}
                    if not coarse_ids:
                        stats["empty_reason"] = "no_32d_candidates"
                        result = RetrieveResult(
                            corpus_id=corpus_id,
                            question=cleaned,
                            question_chunks=tuple(question_chunks_32),
                            corpus_chunk_count=total_256,
                            candidate_count=0,
                            keep_count=0,
                            hits=(),
                            retrieval_path="32d->256d->full",
                            coarse_candidate_count=0,
                            coarse_threshold=resolved_coarse_threshold,
                            manifold_threshold=resolved_tiered_manifold_threshold,
                            fallback_reason=None,
                            stats=stats,
                        )
                        finalize_retrieval_stats(stats, result, started)
                        return result
                    with timed(stats, "filter_256"):
                        candidates_256, by_id = filter_candidates_vector_256_sql(
                            conn,
                            coarse_ids,
                            question_chunks_32,
                            threshold=resolved_tiered_manifold_threshold,
                        )
                    result = _rank_candidates_full(
                        conn,
                        corpus_id=corpus_id,
                        question=cleaned,
                        question_chunks=question_chunks_32,
                        corpus_chunk_count=total_256,
                        candidates_256=candidates_256,
                        by_id=by_id,
                        retrieval_path="32d->256d->full",
                        manifold_threshold=resolved_tiered_manifold_threshold,
                        coarse_candidate_count=len(coarse_candidates),
                        coarse_threshold=resolved_coarse_threshold,
                        similarity_32_by_id=similarity_32_by_id,
                        fallback_reason=None,
                        stats=stats,
                    )
                    finalize_retrieval_stats(stats, result, started)
                    return result

            LOGGER.warning("%s", fallback_reason)
            with timed(stats, "filter_256"):
                candidates_256, by_id = filter_corpus_vector_256_sql(
                    conn,
                    corpus_id,
                    question_chunks,
                    threshold=resolved_manifold_threshold,
                )
            result = _rank_candidates_full(
                conn,
                corpus_id=corpus_id,
                question=cleaned,
                question_chunks=question_chunks,
                corpus_chunk_count=total_256,
                candidates_256=candidates_256,
                by_id=by_id,
                retrieval_path="256d->full (fallback)",
                manifold_threshold=resolved_manifold_threshold,
                coarse_candidate_count=None,
                coarse_threshold=None,
                fallback_reason=fallback_reason,
                stats=stats,
            )
            finalize_retrieval_stats(stats, result, started)
            return result

        # chunk_count <= tiered_chunk_threshold: skip 32-d, use 256-d (>= 0.45) -> full.
        with timed(stats, "filter_256"):
            (
                chunk_ids,
                document_ids,
                bodies,
                metadata_rows,
                corpus_256,
            ) = load_corpus_vector_256(conn, corpus_id)
            by_id = {
                chunk_id: (document_id, body, metadata)
                for chunk_id, document_id, body, metadata in zip(
                    chunk_ids, document_ids, bodies, metadata_rows
                )
            }
            candidates_256 = filter_manifold_candidates(
                question_chunks,
                chunk_ids,
                corpus_256,
                threshold=resolved_manifold_threshold,
            )
        result = _rank_candidates_full(
            conn,
            corpus_id=corpus_id,
            question=cleaned,
            question_chunks=question_chunks,
            corpus_chunk_count=len(chunk_ids),
            candidates_256=candidates_256,
            by_id=by_id,
            retrieval_path="256d->full",
            manifold_threshold=resolved_manifold_threshold,
            coarse_candidate_count=None,
            coarse_threshold=None,
            fallback_reason=None,
            stats=stats,
        )
        finalize_retrieval_stats(stats, result, started)
        return result
    finally:
        if owns_connection:
            conn.close()


def result_to_dict(result: RetrieveResult) -> dict:
    """JSON-serialisable view of a retrieval result for the CLI and HTTP API."""
    embedding_dim = (
        int(result.question_chunks[0].vector_1500.shape[0])
        if result.question_chunks
        else EMBEDDING_DIM
    )
    retrieval_path = getattr(result, "retrieval_path", "256d->full")
    if not isinstance(retrieval_path, str):
        retrieval_path = "256d->full"
    coarse_candidate_count = getattr(result, "coarse_candidate_count", None)
    if not isinstance(coarse_candidate_count, int) or isinstance(coarse_candidate_count, bool):
        coarse_candidate_count = None
    coarse_threshold = getattr(result, "coarse_threshold", None)
    if not isinstance(coarse_threshold, (int, float)) or isinstance(coarse_threshold, bool):
        coarse_threshold = None
    manifold_threshold = getattr(result, "manifold_threshold", MANIFOLD_COSINE_MIN)
    if retrieval_path in (PCA_RETRIEVAL_PATH, EXACT_RETRIEVAL_PATH):
        manifold_threshold = None
    elif not isinstance(manifold_threshold, (int, float)) or isinstance(manifold_threshold, bool):
        manifold_threshold = MANIFOLD_COSINE_MIN
    else:
        manifold_threshold = float(manifold_threshold)
    fallback_reason = getattr(result, "fallback_reason", None)
    if not isinstance(fallback_reason, str):
        fallback_reason = None
    return {
        "corpus_id": result.corpus_id,
        "question": result.question,
        "embedding_dim": embedding_dim,
        "question_chunk_count": len(result.question_chunks),
        "corpus_chunk_count": result.corpus_chunk_count,
        "retrieval_path": retrieval_path,
        "coarse_candidate_count": coarse_candidate_count,
        "coarse_threshold": coarse_threshold,
        "manifold_threshold": manifold_threshold,
        "fallback_reason": fallback_reason,
        "candidate_count": result.candidate_count,
        "keep_count": result.keep_count,
        "hits": [
            {
                "chunk_id": hit.chunk_id,
                "document_id": hit.document_id,
                "similarity_32": getattr(hit, "similarity_32", None),
                "similarity_256": hit.similarity_256,
                "similarity_1500": hit.similarity_1500,
                "metadata": hit.metadata,
                "body": hit.body,
            }
            for hit in result.hits
        ],
        "stats": stats_of(result),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m corpusfit.retrieve",
        description=(
            "Chunk and embed a question. For >10,000-chunk corpora take the top "
            "200 PCA-256 candidates and re-rank on full vectors; for smaller "
            "corpora search the full vectors exactly."
        ),
    )
    parser.add_argument(
        "--corpus-id",
        type=int,
        required=True,
        help="Corpus (collection) id to search.",
    )
    parser.add_argument(
        "--question",
        required=True,
        help="Question text. Chunked with the same rules as documents.",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=DEFAULT_MAX_TOKENS,
        help=f"Maximum tokens per question chunk (default {DEFAULT_MAX_TOKENS})",
    )
    parser.add_argument(
        "--overlap-tokens",
        type=int,
        default=None,
        help="Overlap tokens between consecutive question chunks (default 25%% of max tokens)",
    )
    parser.add_argument(
        "--encoder-dir",
        type=Path,
        default=None,
        help="Directory that holds saved encoder .npz files",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print the full result as JSON.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if str(_SERVICE_ROOT) not in sys.path:
        sys.path.insert(0, str(_SERVICE_ROOT))
    try:
        result = retrieve(
            args.question,
            args.corpus_id,
            encoder_root=args.encoder_dir,
            max_tokens=args.max_tokens,
            overlap_tokens=args.overlap_tokens,
        )
    except (RetrieveError, IngestError, EmbeddingError, FitError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # pragma: no cover - unexpected IO/database failures
        print(f"error: retrieve failed: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(result_to_dict(result), ensure_ascii=False, indent=2))
        return 0
    if result.fallback_reason:
        print(f"warning: {result.fallback_reason}", file=sys.stderr)
    stage_summary = (
        f"candidates_32={result.coarse_candidate_count} "
        f"candidates_256={result.candidate_count}"
        if result.coarse_candidate_count is not None
        else f"candidates={result.candidate_count}"
    )
    print(
        f"corpus_id={result.corpus_id} path={result.retrieval_path} "
        f"question_chunks={len(result.question_chunks)} "
        f"corpus_chunks={result.corpus_chunk_count} "
        f"{stage_summary} keep={result.keep_count}"
    )
    stats = stats_of(result)
    if stats:
        print(f"stats {format_retrieval_stats(stats)}")
        for warning in stats.get("warnings") or []:
            print(f"warning: {warning}", file=sys.stderr)
    for rank, hit in enumerate(result.hits, start=1):
        preview = " ".join(hit.body.split())
        if len(preview) > 120:
            preview = preview[:117] + "..."
        sim32_prefix = (
            f"sim32={hit.similarity_32:.4f} "
            if hit.similarity_32 is not None
            else ""
        )
        print(
            f"{rank}. chunk_id={hit.chunk_id} "
            f"{sim32_prefix}sim256={hit.similarity_256:.4f} sim1500={hit.similarity_1500:.4f} "
            f"{preview}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
