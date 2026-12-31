"""Chunk cleaned Markdown, embed with local Qwen, and store the rows.

CLI ingest starts a new corpus. ``session_id`` is left blank and
``corpus.last_access`` is set to NOW() on insert. The web pipeline can append
later documents to an existing ``corpus_id``. When convert.py is present,
Word, PDF, text, and .tab files are converted to Markdown before chunking.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable
from itertools import islice
import json
import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence
from urllib.parse import unquote, urlparse

import numpy as np

from corpusfit import (
    BRITANNICA_CORPUS_ID,
    BRITANNICA_CORPUS_LABEL,
    EMBEDDING_DIM,
    PROTECTED_CORPUS_IDS,
)
from corpusfit.chunk import (
    DEFAULT_DOCUMENT_TYPE,
    DEFAULT_MAX_TOKENS,
    DEFAULT_OVERLAP_RATIO,
    MarkdownChunk,
    iter_chunks,
    normalize_document_type,
)
from corpusfit.embed import (
    active_embed_batch_size,
    active_embed_texts,
    resolve_embedding_provider,
    stub_embed_texts,
)
from corpusfit.envfile import env_setting
from corpusfit.jobs import JobCancelled, check_cancelled
from corpusfit.qwen_embed import (
    EmbeddingError,
    embed_batch_size,
    embed_texts,
    qwen_reachable,
)
from corpusfit.voyage_embed import embed_texts as voyage_embed_texts

logger = logging.getLogger(__name__)

_SERVICE_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_ENCODER_DIR = _SERVICE_ROOT / "var" / "encoders"
SESSION_CORPUS_TTL_DAYS = 14
SESSION_CORPUS_MAX_AGE_HOURS = 24.0 * SESSION_CORPUS_TTL_DAYS
_MARKDOWN_SUFFIXES = {".md", ".markdown", ".txt", ".text", ".tab"}
_TEXT_CONVERT_SUFFIXES = {".txt", ".text", ".tab"}
_CONVERT_SUFFIXES = {".docx", ".pdf", ".txt", ".text", ".md", ".tab"}
_DEFAULT_DATABASE_URL = "mysql://corpusfit:password@127.0.0.1:3306/corpus_fit"
_ALLOWED_DB_HOSTS = {"127.0.0.1", "localhost"}
VECTOR_BLOB_MAGIC = b"CFV1"

# MariaDB MEDIUMTEXT caps at 16 MiB - 1 and default max_allowed_packet is 16 MiB.
# Keep documents.markdown safely below both while full text lives in chunks.body.
DEFAULT_DOCUMENT_MARKDOWN_MAX_BYTES = 4 * 1024 * 1024
HARD_DOCUMENT_MARKDOWN_MAX_BYTES = 15 * 1024 * 1024


class IngestError(RuntimeError):
    """Raised when a document cannot be ingested."""


class ProtectedCorpusError(IngestError):
    """Raised when a write, delete, or prune targets a protected read-only corpus."""


def is_protected_corpus_id(corpus_id: int | None) -> bool:
    """Return True when ``corpus_id`` is a read-only preset corpus (e.g. Britannica #1)."""
    return (
        isinstance(corpus_id, int)
        and not isinstance(corpus_id, bool)
        and corpus_id in PROTECTED_CORPUS_IDS
    )


def assert_mutable_corpus_id(corpus_id: int, *, action: str = "modified") -> None:
    """Reject mutations or deletions targeting protected preset corpora such as corpus #1."""
    if is_protected_corpus_id(corpus_id):
        raise ProtectedCorpusError(
            f"Corpus {corpus_id} ({BRITANNICA_CORPUS_LABEL}) is read-only and cannot be {action}."
        )


def _reserve_protected_corpus_ids(conn) -> None:
    """Ensure new user session corpora never receive a protected corpus id (e.g. 1)."""
    min_user_id = max(PROTECTED_CORPUS_IDS) + 1
    with conn.cursor() as cursor:
        try:
            cursor.execute(f"ALTER TABLE corpus AUTO_INCREMENT = {min_user_id}")
        except Exception:
            pass


@dataclass(frozen=True)
class IngestResult:
    corpus_id: int
    document_id: int
    filename: str
    chunk_count: int
    markdown_truncated: bool = False


def document_markdown_max_bytes() -> int:
    """Return max UTF-8 byte length stored in ``documents.markdown``."""
    raw = env_setting(
        "CORPUSFIT_DOCUMENT_MARKDOWN_MAX_BYTES",
        str(DEFAULT_DOCUMENT_MARKDOWN_MAX_BYTES),
    ).strip()
    if not raw:
        return DEFAULT_DOCUMENT_MARKDOWN_MAX_BYTES
    try:
        parsed = int(raw)
    except ValueError:
        return DEFAULT_DOCUMENT_MARKDOWN_MAX_BYTES
    if parsed <= 0:
        return DEFAULT_DOCUMENT_MARKDOWN_MAX_BYTES
    return min(parsed, HARD_DOCUMENT_MARKDOWN_MAX_BYTES)


def truncate_markdown_for_storage(
    markdown: str,
    max_bytes: int | None = None,
) -> tuple[str, bool]:
    """Return ``(stored_markdown, was_truncated)`` bounded to ``max_bytes`` UTF-8 bytes.

    Avoids encoding the full string when it is clearly larger than ``max_bytes``
    and truncates cleanly on a UTF-8 character/line boundary with a notice that
    the full document is stored across ``chunks``.
    """
    limit = (
        document_markdown_max_bytes()
        if max_bytes is None
        else max(1, min(int(max_bytes), HARD_DOCUMENT_MARKDOWN_MAX_BYTES))
    )
    if len(markdown) <= limit // 4:
        return markdown, False
    if len(markdown) <= limit and len(markdown.encode("utf-8")) <= limit:
        return markdown, False

    marker = (
        "\n\n[Truncated for documents.markdown storage; "
        f"full document ({len(markdown):,} characters) is stored across chunks.]\n"
    )
    marker_bytes = marker.encode("utf-8")
    if limit <= len(marker_bytes):
        clipped = markdown[:limit].encode("utf-8")[:limit].decode("utf-8", errors="ignore")
        return clipped, True

    budget = limit - len(marker_bytes)
    prefix = markdown[:budget].encode("utf-8")[:budget].decode("utf-8", errors="ignore")
    last_newline = prefix.rfind("\n")
    if last_newline >= len(prefix) // 2:
        prefix = prefix[:last_newline]
    prefix = prefix.rstrip()
    return prefix + marker, True


def load_cleaned_markdown(path: str | Path) -> tuple[str, str]:
    """Return ``(filename, cleaned_markdown)`` for a local file in a single read."""
    source = Path(path)
    if not source.is_file():
        raise IngestError(f"file not found: {source}")
    suffix = source.suffix.lower()
    filename = source.name
    if suffix in _TEXT_CONVERT_SUFFIXES:
        convert_file = _convert_file()
        if convert_file is not None:
            return filename, _normalize_newlines(convert_file(source))
        return filename, _normalize_newlines(_read_text(source))
    if suffix in _MARKDOWN_SUFFIXES and suffix not in {".docx", ".pdf"}:
        return filename, _normalize_newlines(_read_text(source))
    if suffix in _CONVERT_SUFFIXES:
        markdown = _convert_required(source)
        return filename, markdown
    raise IngestError(
        f"unsupported file type {suffix or '(none)'}; "
        "expected Markdown, or a Word/PDF/text/.tab file when convert.py is present"
    )


def ingest_markdown(
    markdown: str,
    filename: str,
    *,
    max_tokens: int | None = None,
    overlap_tokens: int | None = None,
    overlap_ratio: float = DEFAULT_OVERLAP_RATIO,
    document_type: str | None = None,
    connection=None,
    corpus_id: int | None = None,
    session_id: str | None = None,
    embed_fn=None,
    page_count: int | None = None,
    precomputed_chunks: Iterable[MarkdownChunk] | None = None,
    persist_batch_size: int | None = None,
    max_markdown_bytes: int | None = None,
    on_log: Callable[[str], None] | None = None,
) -> IngestResult:
    """Stream-chunk, embed, and incrementally persist one cleaned Markdown document.

    Chunks are pulled lazily in ``batch_size`` windows from ``iter_chunks`` so
    huge documents never materialize every token span or chunk in RAM. Each
    embedded batch is inserted and committed to MariaDB as soon as its 1500-d
    vectors return, keeping ``chunks.vector_256`` NULL until ``fit_corpus`` or
    ``fine_tune_corpus`` projects the collection.
    """
    normalized_type = normalize_document_type(document_type)
    cleaned = _normalize_newlines(markdown)
    chunk_iter = (
        iter(precomputed_chunks)
        if precomputed_chunks is not None
        else iter_chunks(
            cleaned,
            max_tokens=max_tokens,
            overlap_tokens=overlap_tokens,
            overlap_ratio=overlap_ratio,
            document_type=normalized_type,
        )
    )
    embedder = embed_fn or _default_document_embed
    batch_size = max(
        1,
        int(
            persist_batch_size
            if persist_batch_size is not None
            else active_embed_batch_size()
        ),
    )

    owns_connection = connection is None
    conn = connect() if owns_connection else ensure_connection(connection)
    created_corpus = corpus_id is None
    persisted_chunks = 0
    resolved_corpus_id: int | None = corpus_id
    document_id: int | None = None
    markdown_truncated = False

    def _refresh_conn():
        nonlocal conn
        next_conn = ensure_connection(conn)
        if next_conn is not conn:
            if owns_connection or conn is not connection:
                try:
                    conn.close()
                except Exception:
                    pass
            conn = next_conn
        return conn

    try:
        resolved_corpus_id, document_id, markdown_truncated = _insert_document_header(
            conn,
            filename,
            cleaned,
            corpus_id=corpus_id,
            session_id=session_id,
            page_count=page_count,
            max_markdown_bytes=max_markdown_bytes,
            on_log=on_log,
        )
        conn.commit()

        while True:
            batch_chunks = list(islice(chunk_iter, batch_size))
            if not batch_chunks:
                break
            check_cancelled()
            batch_vectors = embedder([chunk.body for chunk in batch_chunks])
            if len(batch_chunks) != len(batch_vectors):
                raise IngestError("chunk and embedding counts do not match")
            active = _refresh_conn()
            _insert_chunk_batch(active, document_id, batch_chunks, batch_vectors)
            active.commit()
            persisted_chunks += len(batch_chunks)

        return IngestResult(
            corpus_id=resolved_corpus_id,
            document_id=document_id,
            filename=filename,
            chunk_count=persisted_chunks,
            markdown_truncated=markdown_truncated,
        )
    except Exception as exc:
        _safe_rollback(conn)
        # Clean up empty header rows if embedding failed before any chunk was persisted.
        # When chunks were already committed, keep them durably (vector_256 stays NULL).
        # A cancelled job always discards its partial document.
        if (persisted_chunks == 0 or isinstance(exc, JobCancelled)) and document_id is not None:
            if isinstance(exc, JobCancelled):
                try:
                    _refresh_conn()
                except Exception:
                    logger.warning("could not reconnect to discard cancelled document")
            _cleanup_empty_document(
                conn,
                document_id,
                resolved_corpus_id if created_corpus else None,
            )
        raise
    finally:
        if owns_connection or conn is not connection:
            conn.close()


def ingest_file(
    path: str | Path,
    *,
    max_tokens: int | None = None,
    overlap_tokens: int | None = None,
    overlap_ratio: float = DEFAULT_OVERLAP_RATIO,
    document_type: str | None = None,
) -> IngestResult:
    filename, markdown = load_cleaned_markdown(path)
    return ingest_markdown(
        markdown,
        filename,
        max_tokens=max_tokens,
        overlap_tokens=overlap_tokens,
        overlap_ratio=overlap_ratio,
        document_type=document_type,
    )


def connect():
    url = database_url()
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    if host not in _ALLOWED_DB_HOSTS:
        raise IngestError(f"refusing database host {host or '(none)'}; use localhost")
    database = (parsed.path or "/").lstrip("/")
    if not database:
        raise IngestError("DATABASE_URL must include a database name")
    user = unquote(parsed.username or "")
    password = unquote(parsed.password or "")
    port = parsed.port or 3306
    errors: list[str] = []
    try:
        import mariadb

        conn = mariadb.connect(
            host=parsed.hostname,
            port=port,
            user=user,
            password=password,
            database=database,
            connect_timeout=30,
        )
        conn.autocommit = False
        conn.corpusfit_paramstyle = "qmark"
        return conn
    except ImportError:
        errors.append("mariadb is not installed")
    except Exception as exc:
        errors.append(f"mariadb connector: {exc}")
    try:
        import pymysql
    except ImportError as exc:
        errors.append("pymysql is not installed")
        raise IngestError("could not connect to MariaDB: " + "; ".join(errors)) from exc
    try:
        conn = pymysql.connect(
            host=parsed.hostname,
            port=port,
            user=user,
            password=password,
            database=database,
            charset="utf8mb4",
            autocommit=False,
            connect_timeout=30,
        )
        conn.corpusfit_paramstyle = "format"
        return conn
    except Exception as exc:
        errors.append(f"pymysql: {exc}")
        raise IngestError("could not connect to MariaDB: " + "; ".join(errors)) from exc


def ensure_connection(conn):
    """Verify ``conn`` is still alive, opening a fresh connection if MariaDB dropped it."""
    ping = getattr(conn, "ping", None)
    if callable(ping):
        try:
            try:
                ping(reconnect=True)
            except TypeError:
                ping()
            return conn
        except Exception:
            try:
                conn.close()
            except Exception:
                pass
            return connect()
    return conn


def _safe_rollback(conn) -> None:
    try:
        conn.rollback()
    except Exception:
        pass


def _param(conn) -> str:
    return "?" if getattr(conn, "corpusfit_paramstyle", "format") == "qmark" else "%s"


def database_url() -> str:
    return env_setting("DATABASE_URL", _DEFAULT_DATABASE_URL)


def _default_document_embed(texts: Sequence[str]) -> list[list[float]]:
    return active_embed_texts(texts, input_type="document")


def encode_vector_blob(vector: Sequence[float]) -> bytes:
    """Pack a finite 1-d float vector into a compact dimension-agnostic BLOB."""
    array = np.ravel(np.asarray(vector, dtype=np.float64))
    if array.shape[0] < 1:
        raise IngestError("chunk embedding vector is empty")
    if not np.all(np.isfinite(array)):
        raise IngestError("chunk embedding vector contains NaN or infinite values")
    return VECTOR_BLOB_MAGIC + array.astype("<f4").tobytes()


def pipeline_embed_texts(
    texts: Sequence[str],
    *,
    input_type: str | None = "document",
    on_batch: Callable[[int, int], None] | None = None,
    on_chunk: Callable[[int, int], None] | None = None,
) -> tuple[list[list[float]], bool]:
    """Embed texts with Voyage AI, local Qwen, or deterministic stub vectors.

    When ``VOYAGE_API_KEY`` is configured (and not overridden via
    ``CORPUSFIT_EMBED_PROVIDER``), uses Voyage AI with ``input_type="document"``
    for corpus chunks and ``input_type="query"`` for questions. Otherwise falls
    back to local Qwen when reachable, or deterministic stub vectors.
    """
    if not texts:
        return [], False
    # Match retrieve.normalize_question so a trailing newline on the last
    # document chunk does not produce a different stub hash than the question.
    cleaned = [
        str(text).replace("\r\n", "\n").replace("\r", "\n").strip() for text in texts
    ]
    provider = resolve_embedding_provider(qwen_is_reachable=qwen_reachable)
    if provider == "voyage":
        return (
            voyage_embed_texts(
                cleaned,
                input_type=input_type,
                on_batch=on_batch,
                on_chunk=on_chunk,
            ),
            False,
        )
    if provider == "qwen":
        return embed_texts(cleaned, on_batch=on_batch, on_chunk=on_chunk), False
    matrix, stub = stub_embed_texts(cleaned, on_chunk=on_chunk)
    if on_batch is not None:
        on_batch(len(cleaned), len(cleaned))
    return matrix.tolist(), stub


def ensure_chunks_vector_full(conn) -> None:
    """Add ``chunks.vector_full`` when an older schema only has ``vector_1500``."""
    with conn.cursor() as cursor:
        try:
            cursor.execute(
                "ALTER TABLE chunks ADD COLUMN IF NOT EXISTS "
                "vector_full MEDIUMBLOB"
            )
        except Exception:
            cursor.execute("SHOW COLUMNS FROM chunks LIKE 'vector_full'")
            if cursor.fetchone() is None:
                raise


def _estimate_pages(markdown: str) -> int:
    stripped = markdown.strip()
    if not stripped:
        return 0
    return max(1, (len(stripped) + 2999) // 3000)


def ensure_document_page_count(conn) -> None:
    """Add ``documents.page_count`` when an older schema is still in use."""
    with conn.cursor() as cursor:
        try:
            cursor.execute(
                "ALTER TABLE documents ADD COLUMN IF NOT EXISTS "
                "page_count INT UNSIGNED NOT NULL DEFAULT 0"
            )
        except Exception:
            cursor.execute("SHOW COLUMNS FROM documents LIKE 'page_count'")
            if cursor.fetchone() is None:
                raise


def corpus_stored_page_count(conn, corpus_id: int) -> int:
    """Return the stored or estimated page total for documents already in a corpus."""
    ensure_document_page_count(conn)
    mark = _param(conn)
    with conn.cursor() as cursor:
        cursor.execute(
            f"SELECT page_count, markdown FROM documents WHERE corpus_id = {mark}",
            (corpus_id,),
        )
        rows = cursor.fetchall()
    total = 0
    for page_count, markdown in rows:
        stored = int(page_count or 0)
        if stored > 0:
            total += stored
        else:
            total += _estimate_pages(markdown or "")
    return total


def corpus_document_count(conn, corpus_id: int) -> int:
    mark = _param(conn)
    with conn.cursor() as cursor:
        cursor.execute(
            f"SELECT COUNT(*) FROM documents WHERE corpus_id = {mark}",
            (corpus_id,),
        )
        row = cursor.fetchone()
    return int(row[0] if row else 0)


def iter_corpus_chunk_texts(conn, corpus_id: int, *, batch_size: int = 1000):
    """Yield ``(document_id, body, start_char, end_char)`` for a corpus in order."""
    mark = _param(conn)
    last_id = 0
    while True:
        with conn.cursor() as cursor:
            cursor.execute(
                "SELECT chunks.id, chunks.document_id, chunks.body, chunks.metadata FROM chunks "
                "INNER JOIN documents ON documents.id = chunks.document_id "
                f"WHERE documents.corpus_id = {mark} AND chunks.id > {mark} "
                f"ORDER BY chunks.id LIMIT {int(batch_size)}",
                (corpus_id, last_id),
            )
            rows = cursor.fetchall()
        rows = list(rows or ())
        for chunk_id, document_id, body, metadata in rows:
            last_id = int(chunk_id)
            if isinstance(body, (bytes, bytearray)):
                body = body.decode("utf-8", "replace")
            start = end = None
            if metadata:
                try:
                    parsed = json.loads(metadata) if isinstance(metadata, (str, bytes, bytearray)) else metadata
                    start, end = int(parsed["start_char"]), int(parsed["end_char"])
                except (ValueError, TypeError, KeyError):
                    start = end = None
            yield int(document_id), str(body or ""), start, end
        if len(rows) < batch_size:
            break
    conn.commit()


def corpus_session_id(conn, corpus_id: int) -> str | None:
    """Return the session token stored on ``corpus_id``, or None."""
    mark = _param(conn)
    with conn.cursor() as cursor:
        cursor.execute(
            f"SELECT session_id FROM corpus WHERE id = {mark}",
            (corpus_id,),
        )
        row = cursor.fetchone()
    if not row:
        raise IngestError(f"corpus {corpus_id} was not found")
    value = row[0]
    return None if value is None else str(value)


def _insert_document_header(
    conn,
    filename: str,
    markdown: str,
    *,
    corpus_id: int | None = None,
    session_id: str | None = None,
    page_count: int | None = None,
    max_markdown_bytes: int | None = None,
    on_log: Callable[[str], None] | None = None,
) -> tuple[int, int, bool]:
    ensure_document_page_count(conn)
    ensure_chunks_vector_full(conn)
    stored_pages = int(page_count) if page_count is not None else _estimate_pages(markdown)
    stored_markdown, was_truncated = truncate_markdown_for_storage(
        markdown, max_bytes=max_markdown_bytes
    )
    if was_truncated:
        stored_bytes = len(stored_markdown.encode("utf-8"))
        notice = (
            f"{filename}: truncated documents.markdown preview to {stored_bytes:,} UTF-8 bytes "
            f"(from {len(markdown):,} characters) to stay within MariaDB MEDIUMTEXT limits; "
            "all chunks are stored in full."
        )
        logger.info("%s", notice)
        if on_log is not None:
            on_log(notice)
    mark = _param(conn)
    if corpus_id is not None:
        assert_mutable_corpus_id(corpus_id, action="appended to or modified")
    if corpus_id is None and session_id is not None:
        _reserve_protected_corpus_ids(conn)
    with conn.cursor() as cursor:
        if corpus_id is None:
            if session_id is None:
                cursor.execute(
                    "INSERT INTO corpus (session_id, last_access) VALUES (NULL, NOW())"
                )
            else:
                cursor.execute(
                    f"INSERT INTO corpus (session_id, last_access) VALUES ({mark}, NOW())",
                    (session_id,),
                )
            corpus_id = int(cursor.lastrowid)
        else:
            cursor.execute(
                f"UPDATE corpus SET last_access = NOW() WHERE id = {mark} "
                f"AND id != {BRITANNICA_CORPUS_ID}",
                (corpus_id,),
            )
        cursor.execute(
            "INSERT INTO documents (filename, corpus_id, markdown, page_count) "
            f"VALUES ({mark}, {mark}, {mark}, {mark})",
            (filename, corpus_id, stored_markdown, stored_pages),
        )
        document_id = int(cursor.lastrowid)
    return corpus_id, document_id, was_truncated


def _insert_chunk_batch(
    conn,
    document_id: int,
    chunks: Sequence[MarkdownChunk],
    vectors: Sequence[Sequence[float]],
) -> None:
    if len(chunks) != len(vectors):
        raise IngestError("chunk and embedding counts do not match")
    if not chunks:
        return
    mark = _param(conn)
    with conn.cursor() as cursor:
        for chunk, vector in zip(chunks, vectors):
            values = [float(value) for value in vector]
            if not values:
                raise IngestError("chunk embedding vector is empty")
            if len(values) == EMBEDDING_DIM:
                cursor.execute(
                    "INSERT INTO chunks (document_id, body, vector_1500, metadata) "
                    f"VALUES ({mark}, {mark}, VEC_FromText({mark}), {mark})",
                    (
                        document_id,
                        chunk.body,
                        json.dumps(values),
                        json.dumps(chunk.metadata),
                    ),
                )
            else:
                cursor.execute(
                    "INSERT INTO chunks (document_id, body, vector_full, metadata) "
                    f"VALUES ({mark}, {mark}, {mark}, {mark})",
                    (
                        document_id,
                        chunk.body,
                        encode_vector_blob(values),
                        json.dumps(chunk.metadata),
                    ),
                )


def _cleanup_empty_document(
    conn,
    document_id: int,
    created_corpus_id: int | None,
) -> None:
    try:
        mark = _param(conn)
        with conn.cursor() as cursor:
            cursor.execute(
                f"DELETE FROM documents WHERE id = {mark} AND corpus_id != {BRITANNICA_CORPUS_ID}",
                (document_id,),
            )
            if created_corpus_id is not None and not is_protected_corpus_id(created_corpus_id):
                cursor.execute(
                    f"DELETE FROM corpus WHERE id = {mark} AND id != {BRITANNICA_CORPUS_ID}",
                    (created_corpus_id,),
                )
        conn.commit()
    except Exception:
        _safe_rollback(conn)


def delete_documents(conn, corpus_id: int, document_ids: Sequence[int]) -> None:
    """Delete documents (and their chunks) from one user corpus."""
    assert_mutable_corpus_id(corpus_id, action="modified")
    if not document_ids:
        return
    mark = _param(conn)
    placeholders = ", ".join(mark for _ in document_ids)
    with conn.cursor() as cursor:
        cursor.execute(
            f"DELETE FROM documents WHERE corpus_id = {mark} "
            f"AND corpus_id != {BRITANNICA_CORPUS_ID} AND id IN ({placeholders})",
            (corpus_id, *document_ids),
        )
    conn.commit()


def encoder_root() -> Path:
    """Return the directory that stores collection encoder ``.npz`` files."""
    raw = os.environ.get("CORPUSFIT_ENCODER_DIR", "").strip()
    if raw:
        return Path(raw)
    return _DEFAULT_ENCODER_DIR


def delete_encoder_artifacts(corpus_id: int, encoder_dir: Path | None = None) -> None:
    """Remove saved encoder files for a user corpus. Corpus #1 is never touched."""
    if is_protected_corpus_id(corpus_id):
        return
    root = Path(encoder_dir) if encoder_dir is not None else encoder_root()
    stem = str(int(corpus_id))
    for name in (f"{stem}.npz", f"{stem}.train.npz", f"{stem}.32.npz", f"{stem}.32.train.npz"):
        path = root / name
        try:
            path.unlink()
        except FileNotFoundError:
            continue
        except OSError:
            logger.warning("could not delete encoder artifact %s", path)


def touch_corpus_last_access(
    conn,
    corpus_id: int,
    *,
    session_id: str | None = None,
) -> bool:
    """Refresh ``corpus.last_access`` for a user corpus. Corpus #1 is never updated."""
    if is_protected_corpus_id(corpus_id):
        return False
    mark = _param(conn)
    with conn.cursor() as cursor:
        if session_id:
            cursor.execute(
                f"UPDATE corpus SET last_access = NOW() WHERE id = {mark} "
                f"AND session_id = {mark} AND id != {BRITANNICA_CORPUS_ID}",
                (corpus_id, session_id),
            )
        else:
            cursor.execute(
                f"UPDATE corpus SET last_access = NOW() WHERE id = {mark} "
                f"AND id != {BRITANNICA_CORPUS_ID}",
                (corpus_id,),
            )
        updated = int(getattr(cursor, "rowcount", 0) or 0)
    conn.commit()
    return updated > 0


def delete_session_corpus(
    conn,
    corpus_id: int,
    *,
    session_id: str,
    encoder_dir: Path | None = None,
) -> bool:
    """Delete one user-owned session corpus while unconditionally protecting corpus #1."""
    assert_mutable_corpus_id(corpus_id, action="deleted")
    if not session_id:
        raise IngestError("a session id is required to delete a user collection")
    mark = _param(conn)
    with conn.cursor() as cursor:
        cursor.execute(
            f"DELETE FROM corpus WHERE id = {mark} AND session_id = {mark} "
            f"AND id != {BRITANNICA_CORPUS_ID}",
            (corpus_id, session_id),
        )
        deleted = int(getattr(cursor, "rowcount", 0) or 0)
    conn.commit()
    if deleted:
        delete_encoder_artifacts(corpus_id, encoder_dir=encoder_dir)
        from corpusfit.pca_cache import drop_pca_vector_cache

        drop_pca_vector_cache(corpus_id)
    return deleted > 0


def prune_expired_session_corpora(
    conn,
    *,
    max_age_hours: float = SESSION_CORPUS_MAX_AGE_HOURS,
    encoder_dir: Path | None = None,
) -> int:
    """Delete non-Britannica corpora whose last_access is more than two weeks old.

    Expiry uses ``corpus.last_access``, not creation time. Rows with a NULL
    ``last_access`` are kept. Corpus #1 is never deleted.
    """
    if not isinstance(max_age_hours, (int, float)) or isinstance(max_age_hours, bool) or max_age_hours <= 0:
        raise ValueError("max_age_hours must be positive")
    max_age_seconds = max(1, int(round(float(max_age_hours) * 3600)))
    mark = _param(conn)
    with conn.cursor() as cursor:
        cursor.execute(
            "SELECT id FROM corpus "
            f"WHERE id != {BRITANNICA_CORPUS_ID} "
            "AND last_access IS NOT NULL "
            f"AND last_access < DATE_SUB(NOW(), INTERVAL {mark} SECOND)",
            (max_age_seconds,),
        )
        expired_ids = [
            int(row[0])
            for row in cursor.fetchall()
            if row and row[0] is not None and not is_protected_corpus_id(int(row[0]))
        ]
        if not expired_ids:
            conn.commit()
            return 0
        placeholders = ", ".join(mark for _ in expired_ids)
        cursor.execute(
            f"DELETE FROM corpus WHERE id IN ({placeholders}) "
            f"AND id != {BRITANNICA_CORPUS_ID}",
            tuple(expired_ids),
        )
        pruned = int(getattr(cursor, "rowcount", 0) or 0)
    conn.commit()
    from corpusfit.pca_cache import drop_pca_vector_cache

    for corpus_id in expired_ids:
        delete_encoder_artifacts(corpus_id, encoder_dir=encoder_dir)
        drop_pca_vector_cache(corpus_id)
    return pruned


def _corpus_is_trained(conn, corpus_id: int, encoder_dir: Path | None = None) -> bool:
    root = Path(encoder_dir) if encoder_dir is not None else encoder_root()
    if (root / f"{int(corpus_id)}.npz").is_file():
        return True
    mark = _param(conn)
    with conn.cursor() as cursor:
        cursor.execute(
            "SELECT COUNT(*) FROM chunks "
            "INNER JOIN documents ON documents.id = chunks.document_id "
            f"WHERE documents.corpus_id = {mark} AND chunks.vector_256 IS NOT NULL",
            (corpus_id,),
        )
        row = cursor.fetchone()
    return int(row[0] if row else 0) > 0


def load_session_corpus(
    conn,
    session_id: str,
    *,
    encoder_dir: Path | None = None,
    touch: bool = True,
) -> dict | None:
    """Load the latest non-expired corpus owned by ``session_id``.

    Prunes idle corpora first. Never returns or mutates corpus #1, never
    creates a new corpus, and never loads another session's collection.
    """
    if not session_id:
        return None
    prune_expired_session_corpora(conn, encoder_dir=encoder_dir)
    mark = _param(conn)
    with conn.cursor() as cursor:
        cursor.execute(
            "SELECT id, session_id, last_access FROM corpus "
            f"WHERE session_id = {mark} AND id != {BRITANNICA_CORPUS_ID} "
            "ORDER BY last_access DESC, id DESC",
            (session_id,),
        )
        row = cursor.fetchone()
    if not row:
        return None
    corpus_id = int(row[0])
    owner = None if row[1] is None else str(row[1])
    if owner != session_id or is_protected_corpus_id(corpus_id):
        return None

    ensure_document_page_count(conn)
    with conn.cursor() as cursor:
        cursor.execute(
            "SELECT id, filename, page_count FROM documents "
            f"WHERE corpus_id = {mark} ORDER BY id ASC",
            (corpus_id,),
        )
        document_rows = cursor.fetchall()
    documents = []
    page_count = 0
    for document_id, filename, stored_pages in document_rows:
        pages = int(stored_pages or 0)
        documents.append(
            {
                "id": int(document_id),
                "filename": str(filename),
                "page_count": pages,
            }
        )
        page_count += max(0, pages)

    trained = _corpus_is_trained(conn, corpus_id, encoder_dir=encoder_dir)
    if touch:
        touch_corpus_last_access(conn, corpus_id, session_id=session_id)
    return {
        "corpus_id": corpus_id,
        "documents": documents,
        "page_count": page_count,
        "document_count": len(documents),
        "trained": trained,
        "ready_to_train": bool(documents) and not trained,
        "ready_to_ask": trained,
    }


def _insert_document(
    conn,
    filename: str,
    markdown: str,
    chunks: Sequence[MarkdownChunk],
    vectors: Sequence[Sequence[float]],
    *,
    corpus_id: int | None = None,
    session_id: str | None = None,
    page_count: int | None = None,
    max_markdown_bytes: int | None = None,
    on_log: Callable[[str], None] | None = None,
) -> IngestResult:
    if len(chunks) != len(vectors):
        raise IngestError("chunk and embedding counts do not match")
    resolved_corpus_id, document_id, was_truncated = _insert_document_header(
        conn,
        filename,
        markdown,
        corpus_id=corpus_id,
        session_id=session_id,
        page_count=page_count,
        max_markdown_bytes=max_markdown_bytes,
        on_log=on_log,
    )
    _insert_chunk_batch(conn, document_id, chunks, vectors)
    return IngestResult(
        corpus_id=resolved_corpus_id,
        document_id=document_id,
        filename=filename,
        chunk_count=len(chunks),
        markdown_truncated=was_truncated,
    )


def _convert_required(source: Path) -> str:
    convert_file = _convert_file()
    if convert_file is None:
        raise IngestError(
            f"{source.suffix} needs convert.py from the document-to-Markdown converter"
        )
    return _normalize_newlines(convert_file(source))


def _convert_file():
    try:
        from corpusfit.convert import convert_file
    except ImportError:
        return None
    return convert_file


def _normalize_newlines(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _read_text(path: Path) -> str:
    data = path.read_bytes()
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        try:
            return data.decode("utf-16")
        except UnicodeDecodeError:
            pass
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def _cli_document_type(value: str) -> str:
    try:
        return normalize_document_type(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m corpusfit.ingest",
        description="Chunk cleaned Markdown, embed with local Qwen, and store the rows.",
    )
    parser.add_argument("inputs", nargs="+", help="Markdown files, or convertible documents")
    parser.add_argument(
        "--document-type",
        type=_cli_document_type,
        metavar="{narrative,web_page,analytical}",
        default=DEFAULT_DOCUMENT_TYPE,
        help=(
            f"Document type preset (default narrative); each uses {DEFAULT_MAX_TOKENS} tokens"
        ),
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help=(
            "Maximum tokens per chunk; overrides --document-type "
            f"(default {DEFAULT_MAX_TOKENS})"
        ),
    )
    parser.add_argument(
        "--overlap-tokens",
        type=int,
        default=None,
        help="Overlap tokens between consecutive chunks (default 25%% of max tokens)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if str(_SERVICE_ROOT) not in sys.path:
        sys.path.insert(0, str(_SERVICE_ROOT))
    try:
        for item in args.inputs:
            result = ingest_file(
                item,
                max_tokens=args.max_tokens,
                overlap_tokens=args.overlap_tokens,
                document_type=args.document_type,
            )
            print(
                f"{result.filename}: corpus_id={result.corpus_id} "
                f"document_id={result.document_id} chunks={result.chunk_count}"
            )
    except (IngestError, EmbeddingError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # pragma: no cover - unexpected IO/database failures
        print(f"error: ingest failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
