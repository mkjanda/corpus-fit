"""Re-embed stored chunk bodies into ``chunks.vector_full``.

This path reads existing ``chunks.body`` rows, embeds them with the current
provider (Voyage ``voyage-4-large`` / 1024-d when configured), and writes
compact ``CFV1`` float32 blobs into ``chunks.vector_full``. It does not
delete the corpus, change chunk text, or overwrite ``vector_1500``,
``vector_256``, or ``vector_32``.

Resume-safe: rows that already have ``vector_full`` are skipped. Corpus
``#1`` (Britannica) is allowed even though UI ingest protects that id.

CLI, from ``services/python``::

    python -m corpusfit.fit --corpus-id 1 --reembed
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

from corpusfit.embed import active_embed_batch_size, active_embedding_info
from corpusfit.fit import FitError, _is_missing_vector_full_error
from corpusfit.ingest import (
    IngestError,
    _param,
    _safe_rollback,
    connect,
    encode_vector_blob,
    ensure_connection,
    pipeline_embed_texts,
)
from corpusfit.qwen_embed import EmbeddingError
from corpusfit.voyage_embed import VoyageEmbeddingError

DEFAULT_REEMBED_PAGE_SIZE = 128

MISSING_VECTOR_FULL_ERROR = (
    "chunks.vector_full is missing; cannot re-embed. Add the MEDIUMBLOB "
    "column chunks.vector_full before retrying. 1024-d embeddings must not "
    "be written into chunks.vector_1500."
)


@dataclass(frozen=True)
class ReembedResult:
    """Outcome of re-embedding one corpus into ``chunks.vector_full``."""

    corpus_id: int
    total: int
    written: int
    skipped: int
    remaining: int
    embedding_dim: int | None
    provider: str
    model: str


def _chunk_body_text(chunk_id: int, value) -> str:
    if value is None:
        raise FitError(f"chunk {chunk_id} has no body to embed")
    if isinstance(value, (bytes, bytearray, memoryview)):
        text = bytes(value).decode("utf-8")
    else:
        text = str(value)
    if not text.strip():
        raise FitError(f"chunk {chunk_id} has an empty body")
    return text


def require_chunks_vector_full(conn) -> None:
    """Fail clearly when ``chunks.vector_full`` is absent.

    Re-embed must not fall back to ``vector_1500``: Voyage 1024-d values
    cannot be stored in ``VECTOR(1500)``.
    """
    with conn.cursor() as cursor:
        try:
            cursor.execute("SELECT chunks.vector_full FROM chunks LIMIT 0")
        except Exception as exc:
            if _is_missing_vector_full_error(exc):
                raise FitError(MISSING_VECTOR_FULL_ERROR) from exc
            raise


def _corpus_chunk_counts(conn, corpus_id: int) -> tuple[int, int]:
    """Return ``(total_chunks, populated_vector_full)`` for ``corpus_id``."""
    mark = _param(conn)
    sql = (
        "SELECT COUNT(*), "
        "SUM(CASE WHEN chunks.vector_full IS NOT NULL THEN 1 ELSE 0 END) "
        "FROM chunks "
        "INNER JOIN documents ON documents.id = chunks.document_id "
        f"WHERE documents.corpus_id = {mark}"
    )
    with conn.cursor() as cursor:
        try:
            cursor.execute(sql, (corpus_id,))
        except Exception as exc:
            if _is_missing_vector_full_error(exc):
                raise FitError(MISSING_VECTOR_FULL_ERROR) from exc
            raise
        row = cursor.fetchone()
    total = int(row[0] or 0) if row else 0
    populated = int(row[1] or 0) if row and row[1] is not None else 0
    return total, populated


def _load_pending_page(
    conn,
    corpus_id: int,
    last_id: int,
    page_size: int,
) -> list[tuple[int, object]]:
    mark = _param(conn)
    sql = (
        "SELECT chunks.id, chunks.body "
        "FROM chunks "
        "INNER JOIN documents ON documents.id = chunks.document_id "
        f"WHERE documents.corpus_id = {mark} "
        f"AND chunks.id > {mark} "
        "AND chunks.vector_full IS NULL "
        "ORDER BY chunks.id "
        f"LIMIT {mark}"
    )
    with conn.cursor() as cursor:
        try:
            cursor.execute(sql, (corpus_id, last_id, page_size))
        except Exception as exc:
            if _is_missing_vector_full_error(exc):
                raise FitError(MISSING_VECTOR_FULL_ERROR) from exc
            raise
        rows = list(cursor.fetchall())
    return [(int(chunk_id), body) for chunk_id, body in rows]


def write_vector_full(
    conn,
    chunk_ids: Sequence[int],
    vectors: Sequence[Sequence[float]],
) -> int:
    """Write CFV1 blobs into ``chunks.vector_full`` for rows that are still NULL.

    Never updates ``body``, ``vector_1500``, ``vector_256``, or ``vector_32``.
    """
    if len(chunk_ids) != len(vectors):
        raise FitError("chunk id count does not match embedding count")
    if not chunk_ids:
        return 0
    mark = _param(conn)
    sql = (
        f"UPDATE chunks SET vector_full = {mark} "
        f"WHERE id = {mark} AND vector_full IS NULL"
    )
    written = 0
    with conn.cursor() as cursor:
        for chunk_id, vector in zip(chunk_ids, vectors):
            try:
                blob = encode_vector_blob(vector)
            except IngestError as exc:
                raise FitError(str(exc)) from exc
            cursor.execute(sql, (blob, int(chunk_id)))
            written += int(getattr(cursor, "rowcount", 1) or 0)
    return written


def _default_embed_fn(texts: Sequence[str]) -> list[list[float]]:
    vectors, stub = pipeline_embed_texts(texts, input_type="document")
    if stub:
        raise FitError(
            "re-embed requires a real embedding provider; configure "
            "VOYAGE_API_KEY or local Qwen embeddings"
        )
    return vectors


def reembed_corpus(
    corpus_id: int,
    *,
    connection=None,
    embed_fn: Callable[[Sequence[str]], Sequence[Sequence[float]]] | None = None,
    page_size: int | None = None,
    on_progress: Callable[[dict], None] | None = None,
) -> ReembedResult:
    """Re-embed pending ``chunks.body`` rows for one corpus into ``vector_full``.

    Allowed for protected corpus ``#1``. Existing ``vector_full`` rows are
    skipped so a interrupted run can resume. Uses the active provider's
    paid-rate batch size; Voyage HTTP 429 responses are retried by the
    embedding client.
    """
    if page_size is not None and page_size < 1:
        raise ValueError("page_size must be at least 1")
    owns_connection = connection is None
    conn = connection or connect()
    write_conn = conn
    try:
        require_chunks_vector_full(conn)
        total, skipped = _corpus_chunk_counts(conn, corpus_id)
        if total == 0:
            raise FitError(f"corpus {corpus_id} has no chunks to re-embed")

        info = active_embedding_info()
        provider = str(info.get("provider") or "")
        model = str(info.get("model") or "")
        resolved_page = (
            int(page_size)
            if page_size is not None
            else max(1, int(active_embed_batch_size() or DEFAULT_REEMBED_PAGE_SIZE))
        )
        embed = embed_fn or _default_embed_fn
        written = 0
        embedding_dim: int | None = None
        last_id = 0
        remaining = total - skipped

        if on_progress is not None:
            on_progress(
                {
                    "stage": "reembed",
                    "corpus_id": corpus_id,
                    "written": written,
                    "skipped": skipped,
                    "remaining": remaining,
                    "total": total,
                    "message": (
                        f"Re-embedding corpus {corpus_id}: {remaining} chunk(s) "
                        f"need vector_full ({skipped} already populated)."
                    ),
                }
            )

        while remaining > 0:
            page = _load_pending_page(conn, corpus_id, last_id, resolved_page)
            if not page:
                break
            chunk_ids = [chunk_id for chunk_id, _body in page]
            bodies = [_chunk_body_text(chunk_id, body) for chunk_id, body in page]
            try:
                vectors = list(embed(bodies))
            except (VoyageEmbeddingError, EmbeddingError, IngestError) as exc:
                raise FitError(str(exc)) from exc
            if len(vectors) != len(chunk_ids):
                raise FitError(
                    f"embedder returned {len(vectors)} vectors for "
                    f"{len(chunk_ids)} chunks"
                )
            if vectors:
                embedding_dim = len(vectors[0])
                for vector in vectors:
                    if len(vector) != embedding_dim:
                        raise FitError(
                            "embedder returned mixed embedding dimensions"
                        )

            write_conn = ensure_connection(conn)
            page_written = write_vector_full(write_conn, chunk_ids, vectors)
            write_conn.commit()
            written += page_written
            last_id = chunk_ids[-1]
            remaining = max(0, remaining - len(chunk_ids))
            if on_progress is not None:
                on_progress(
                    {
                        "stage": "reembed",
                        "corpus_id": corpus_id,
                        "written": written,
                        "skipped": skipped,
                        "remaining": remaining,
                        "total": total,
                        "message": (
                            f"Re-embedded {written} chunk(s) for corpus "
                            f"{corpus_id}; remaining={remaining}."
                        ),
                    }
                )

        total_after, populated_after = _corpus_chunk_counts(write_conn, corpus_id)
        remaining_after = max(0, total_after - populated_after)
        return ReembedResult(
            corpus_id=corpus_id,
            total=total_after,
            written=written,
            skipped=skipped,
            remaining=remaining_after,
            embedding_dim=embedding_dim,
            provider=provider,
            model=model,
        )
    except Exception:
        _safe_rollback(write_conn)
        raise
    finally:
        if write_conn is not conn:
            write_conn.close()
        if owns_connection:
            conn.close()


def reembed_collections(
    corpus_ids: Sequence[int],
    *,
    connection=None,
    embed_fn: Callable[[Sequence[str]], Sequence[Sequence[float]]] | None = None,
    page_size: int | None = None,
    on_progress: Callable[[dict], None] | None = None,
) -> list[ReembedResult]:
    """Re-embed one or more corpora. ``corpus_ids`` is required."""
    ids = [int(corpus_id) for corpus_id in corpus_ids]
    if not ids:
        raise FitError("--reembed requires --corpus-id")
    owns_connection = connection is None
    conn = connection or connect()
    try:
        return [
            reembed_corpus(
                corpus_id,
                connection=conn,
                embed_fn=embed_fn,
                page_size=page_size,
                on_progress=on_progress,
            )
            for corpus_id in ids
        ]
    finally:
        if owns_connection:
            conn.close()
