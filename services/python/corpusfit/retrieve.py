"""Two-stage question retrieval against one fitted corpus.

Given a question and a ``corpus_id``, retrieval follows the README pipeline
and the query-time contract for this collection:

1. Chunk the question with the same Markdown chunker used for documents.
2. Embed every question chunk with local Qwen at ``http://127.0.0.1:11434``,
   then project those 1500-d embeddings through that corpus's saved
   autoencoder so each question chunk becomes a 256-d manifold vector.
3. Load the corpus chunks' stored 256-d vectors and keep a corpus chunk when
   its cosine similarity to any question-chunk 256-d vector is greater than
   0.45. The 256-d stage is the coarse filter.
4. Load the original 1500-d vectors for only those surviving chunks.
5. Rank the survivors by 1500-d cosine similarity to the question chunks and
   keep the top 5 to 8 hits. The exact cutoff is the steepest consecutive
   drop in that 5-to-8 window (see ``keep_count_from_dropoff``).

Collections are never mixed: the encoder file and the MariaDB rows both
belong to the single ``corpus_id`` the caller names. The original 1500-d
columns are read and never written. Language-model answering is out of
scope; this module returns the ranked passages.

CLI, from ``services/python``::

    python -m corpusfit.retrieve --corpus-id 1 --question "What is a piston?"
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from corpusfit import EMBEDDING_DIM, MANIFOLD_DIM
from corpusfit.chunk import (
    DEFAULT_MAX_TOKENS,
    DEFAULT_OVERLAP_RATIO,
    MarkdownChunk,
    chunk_markdown,
)
from corpusfit.device import max_cosine_against_matrix
from corpusfit.embed import active_embed_texts
from corpusfit.fit import (
    FitError,
    _is_missing_vector_full_error,
    encoder_dir,
    parse_vector,
)
from corpusfit.ingest import IngestError, _param, connect
from corpusfit.project import encoder_input_dim, encoder_path, project_vectors
from corpusfit.qwen_embed import EmbeddingError


def embed_texts(texts: Sequence[str]) -> list[list[float]]:
    """Embed question chunks with the active provider using ``input_type='query'``."""
    return active_embed_texts(texts, input_type="query")

# Coarse filter on the autoencoder manifold. A corpus chunk is a candidate
# only when at least one question chunk is strictly closer than this cosine.
MANIFOLD_COSINE_MIN = 0.45

# After 1500-d re-ranking, return at least this many hits when that many
# candidates survived the 256-d filter, and never more than MAX_KEEP.
MIN_KEEP = 5
MAX_KEEP = 8

_SERVICE_ROOT = Path(__file__).resolve().parents[1]


class RetrieveError(RuntimeError):
    """Raised when a question cannot be retrieved against a corpus."""


@dataclass(frozen=True)
class QuestionChunk:
    """One question slice after the same token chunking documents receive.

    ``body``, ``start_char`` (also ``offset``), ``end_char``, and ``index``
    come from ``chunk_markdown`` (default 128 tokens with 25% overlap,
    matching the Narrative preset).
    ``vector_1500`` is the local Qwen embedding. ``vector_256`` is that
    embedding after the corpus encoder has projected it onto the 256-d
    manifold.
    """

    body: str
    offset: int
    vector_1500: np.ndarray
    vector_256: np.ndarray
    end_char: int = 0
    index: int = 0

    @property
    def start_char(self) -> int:
        return self.offset


@dataclass(frozen=True)
class RetrievedChunk:
    """One corpus chunk that survived both retrieval stages."""

    chunk_id: int
    document_id: int
    body: str
    metadata: dict | None
    # Best 256-d cosine against any question chunk. This is the coarse score
    # that had to exceed MANIFOLD_COSINE_MIN.
    similarity_256: float
    # Best 1500-d cosine against any question chunk. Ranking uses this score.
    similarity_1500: float


@dataclass(frozen=True)
class RetrieveResult:
    """Ranked passages for one question against one corpus."""

    corpus_id: int
    question: str
    question_chunks: tuple[QuestionChunk, ...]
    # How many corpus chunks had a stored 256-d vector.
    corpus_chunk_count: int
    # How many of those passed the 0.45 manifold filter.
    candidate_count: int
    # How many hits the dropoff rule kept (between MIN_KEEP and MAX_KEEP
    # when enough candidates exist).
    keep_count: int
    hits: tuple[RetrievedChunk, ...]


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
    """Read full-dimension embeddings for the candidate ids that survived stage 1.

    Reads ``chunks.vector_full`` when present and falls back to
    ``chunks.vector_1500`` so both Voyage (e.g. 1024-d/2048-d) and legacy
    1500-d corpora re-rank cleanly. Only the filtered ids are requested, so
    stage-2 re-ranking never scans the whole corpus.
    """
    if not chunk_ids:
        return {}
    mark = _param(conn)
    placeholders = ", ".join(mark for _ in chunk_ids)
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
    params = tuple(int(chunk_id) for chunk_id in chunk_ids)
    with conn.cursor() as cursor:
        try:
            cursor.execute(sql, params)
        except Exception as exc:
            if not _is_missing_vector_full_error(exc):
                raise
            cursor.execute(legacy_sql, params)
        rows = cursor.fetchall()
    found: dict[int, np.ndarray] = {}
    resolved_dim = expected_dim
    for chunk_id, raw in rows:
        try:
            parsed = parse_vector(raw, resolved_dim)
        except FitError as exc:
            raise RetrieveError(str(exc)) from exc
        if resolved_dim is None:
            resolved_dim = int(parsed.shape[0])
        found[int(chunk_id)] = parsed
    missing = [int(chunk_id) for chunk_id in chunk_ids if int(chunk_id) not in found]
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
        matrix_256 = project_vectors(encoder_file, matrix_1500)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        raise RetrieveError(str(exc)) from exc
    if matrix_256.shape != (len(chunks), MANIFOLD_DIM):
        raise RetrieveError("encoder projection is not 256-dimensional")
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


def filter_manifold_candidates(
    question_chunks: Sequence[QuestionChunk],
    chunk_ids: Sequence[int],
    corpus_vectors_256: np.ndarray,
    threshold: float = MANIFOLD_COSINE_MIN,
) -> list[tuple[int, float]]:
    """Keep corpus chunks whose 256-d cosine to the question is > ``threshold``.

    Comparison is cosine similarity on the 256-d manifold. The threshold is
    strict: a score of exactly 0.45 is discarded. When the question has
    several chunks, the corpus chunk's score is the best cosine against any
    of those question chunks.
    """
    if corpus_vectors_256.ndim != 2 or corpus_vectors_256.shape[1] != MANIFOLD_DIM:
        raise RetrieveError(f"corpus manifold vectors must have shape (N, {MANIFOLD_DIM})")
    if len(chunk_ids) != corpus_vectors_256.shape[0]:
        raise RetrieveError("chunk id count does not match 256-d vector count")
    question_256 = np.vstack([chunk.vector_256 for chunk in question_chunks])
    kept: list[tuple[int, float]] = []
    for chunk_id, vector in zip(chunk_ids, corpus_vectors_256):
        score = max_cosine_against_questions(vector, question_256)
        if score > threshold:
            kept.append((int(chunk_id), score))
    return kept


def retrieve(
    question: str,
    corpus_id: int,
    *,
    connection=None,
    encoder_root: Path | None = None,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    overlap_tokens: int | None = None,
    overlap_ratio: float = DEFAULT_OVERLAP_RATIO,
    manifold_threshold: float = MANIFOLD_COSINE_MIN,
    embed_fn=None,
    encoder_file: Path | None = None,
) -> RetrieveResult:
    """Retrieve ranked passages for ``question`` from corpus ``corpus_id``.

    The five steps in the module docstring run in order. Database access is
    read-only. The collection encoder is loaded from
    ``services/python/var/encoders/{corpus_id}.npz`` unless ``encoder_root``
    or ``CORPUSFIT_ENCODER_DIR`` overrides that directory.
    """
    if not isinstance(corpus_id, int) or isinstance(corpus_id, bool) or corpus_id < 1:
        raise RetrieveError("corpus_id must be a positive integer")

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
    question_chunks = embed_and_project_question(
        markdown_chunks, resolved_encoder, embed_fn=embed_fn
    )

    owns_connection = connection is None
    conn = connection or connect()
    try:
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
        candidates = filter_manifold_candidates(
            question_chunks,
            chunk_ids,
            corpus_256,
            threshold=manifold_threshold,
        )
        if not candidates:
            return RetrieveResult(
                corpus_id=corpus_id,
                question=cleaned,
                question_chunks=tuple(question_chunks),
                corpus_chunk_count=len(chunk_ids),
                candidate_count=0,
                keep_count=0,
                hits=(),
            )

        candidate_ids = [chunk_id for chunk_id, _score in candidates]
        question_dim = int(question_chunks[0].vector_1500.shape[0])
        vectors_1500 = load_chunk_vectors_1500(
            conn, candidate_ids, expected_dim=question_dim
        )
        question_1500 = np.vstack([chunk.vector_1500 for chunk in question_chunks])
        scored: list[RetrievedChunk] = []
        similarity_256 = {chunk_id: score for chunk_id, score in candidates}
        for chunk_id in candidate_ids:
            document_id, body, metadata = by_id[chunk_id]
            score_1500 = max_cosine_against_questions(
                vectors_1500[chunk_id], question_1500
            )
            scored.append(
                RetrievedChunk(
                    chunk_id=chunk_id,
                    document_id=document_id,
                    body=body,
                    metadata=metadata,
                    similarity_256=similarity_256[chunk_id],
                    similarity_1500=score_1500,
                )
            )
        # Highest 1500-d cosine first. Chunk id breaks ties so the order is
        # stable across runs.
        scored.sort(key=lambda hit: (-hit.similarity_1500, hit.chunk_id))
        keep = keep_count_from_dropoff([hit.similarity_1500 for hit in scored])
        hits = tuple(scored[:keep])
        return RetrieveResult(
            corpus_id=corpus_id,
            question=cleaned,
            question_chunks=tuple(question_chunks),
            corpus_chunk_count=len(chunk_ids),
            candidate_count=len(candidates),
            keep_count=keep,
            hits=hits,
        )
    finally:
        if owns_connection:
            conn.close()


def result_to_dict(result: RetrieveResult) -> dict:
    """JSON-serialisable view of a retrieval result for the CLI."""
    embedding_dim = (
        int(result.question_chunks[0].vector_1500.shape[0])
        if result.question_chunks
        else EMBEDDING_DIM
    )
    return {
        "corpus_id": result.corpus_id,
        "question": result.question,
        "embedding_dim": embedding_dim,
        "question_chunk_count": len(result.question_chunks),
        "corpus_chunk_count": result.corpus_chunk_count,
        "candidate_count": result.candidate_count,
        "keep_count": result.keep_count,
        "hits": [
            {
                "chunk_id": hit.chunk_id,
                "document_id": hit.document_id,
                "similarity_256": hit.similarity_256,
                "similarity_1500": hit.similarity_1500,
                "metadata": hit.metadata,
                "body": hit.body,
            }
            for hit in result.hits
        ],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m corpusfit.retrieve",
        description=(
            "Chunk a question, embed it with local Qwen, project it with the "
            "corpus autoencoder, filter 256-d neighbors above cosine 0.45, "
            "and re-rank those chunks on their 1500-d vectors."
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
    print(
        f"corpus_id={result.corpus_id} question_chunks={len(result.question_chunks)} "
        f"corpus_chunks={result.corpus_chunk_count} "
        f"candidates={result.candidate_count} keep={result.keep_count}"
    )
    for rank, hit in enumerate(result.hits, start=1):
        preview = " ".join(hit.body.split())
        if len(preview) > 120:
            preview = preview[:117] + "..."
        print(
            f"{rank}. chunk_id={hit.chunk_id} "
            f"sim256={hit.similarity_256:.4f} sim1500={hit.similarity_1500:.4f} "
            f"{preview}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
