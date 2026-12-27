"""Chunk cleaned Markdown, embed with local Qwen, and store the rows.

CLI ingest starts a new corpus. ``session_id`` is left blank and
``corpus.last_access`` is set to NOW() on insert. The web pipeline can append
later documents to an existing ``corpus_id``. When convert.py is present,
Word, PDF, text, and .tab files are converted to Markdown before chunking.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence
from urllib.parse import unquote, urlparse

from corpusfit.chunk import (
    DEFAULT_MAX_TOKENS,
    DEFAULT_OVERLAP_RATIO,
    MarkdownChunk,
    chunk_markdown,
    normalize_document_type,
)
from corpusfit.envfile import env_setting
from corpusfit.qwen_embed import (
    EmbeddingError,
    embed_batch_size,
    embed_texts,
    qwen_reachable,
)

_SERVICE_ROOT = Path(__file__).resolve().parents[1]
_MARKDOWN_SUFFIXES = {".md", ".markdown", ".txt", ".text", ".tab"}
_CONVERT_SUFFIXES = {".docx", ".pdf", ".txt", ".text", ".md", ".tab"}
_DEFAULT_DATABASE_URL = "mysql://corpusfit:password@127.0.0.1:3306/corpus_fit"
_ALLOWED_DB_HOSTS = {"127.0.0.1", "localhost"}


class IngestError(RuntimeError):
    """Raised when a document cannot be ingested."""


@dataclass(frozen=True)
class IngestResult:
    corpus_id: int
    document_id: int
    filename: str
    chunk_count: int


def load_cleaned_markdown(path: str | Path) -> tuple[str, str]:
    """Return ``(filename, cleaned_markdown)`` for a local file."""
    source = Path(path)
    if not source.is_file():
        raise IngestError(f"file not found: {source}")
    suffix = source.suffix.lower()
    filename = source.name
    if suffix in _MARKDOWN_SUFFIXES and suffix not in {".docx", ".pdf"}:
        markdown = _normalize_newlines(_read_text(source))
        if suffix in {".txt", ".text", ".tab"}:
            markdown = _maybe_convert(source, markdown)
        return filename, markdown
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
    precomputed_chunks: Sequence[MarkdownChunk] | None = None,
    persist_batch_size: int | None = None,
) -> IngestResult:
    """Chunk, embed, and incrementally persist one cleaned Markdown document.

    Each embedded batch is inserted and committed to MariaDB as soon as its
    1500-d vectors return, keeping ``chunks.vector_256`` NULL until
    ``fit_corpus`` or ``fine_tune_corpus`` projects the collection. That avoids
    buffering every 1500-d vector in RAM on huge corpora, keeps the database
    connection active, and keeps partial runs invisible to ``/ask`` retrieval.
    """
    normalized_type = normalize_document_type(document_type)
    cleaned = _normalize_newlines(markdown)
    chunks = (
        list(precomputed_chunks)
        if precomputed_chunks is not None
        else chunk_markdown(
            cleaned,
            max_tokens=max_tokens,
            overlap_tokens=overlap_tokens,
            overlap_ratio=overlap_ratio,
            document_type=normalized_type,
        )
    )
    embedder = embed_fn or embed_texts
    batch_size = max(
        1,
        int(persist_batch_size if persist_batch_size is not None else embed_batch_size()),
    )

    owns_connection = connection is None
    conn = connect() if owns_connection else ensure_connection(connection)
    created_corpus = corpus_id is None
    persisted_chunks = 0
    resolved_corpus_id: int | None = corpus_id
    document_id: int | None = None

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
        resolved_corpus_id, document_id = _insert_document_header(
            conn,
            filename,
            cleaned,
            corpus_id=corpus_id,
            session_id=session_id,
            page_count=page_count,
        )
        conn.commit()

        for start in range(0, len(chunks), batch_size):
            batch_chunks = chunks[start : start + batch_size]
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
        )
    except Exception:
        _safe_rollback(conn)
        # Clean up empty header rows if embedding failed before any chunk was persisted.
        # When chunks were already committed, keep them durably (vector_256 stays NULL).
        if persisted_chunks == 0 and document_id is not None:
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


def pipeline_embed_texts(
    texts: Sequence[str],
    *,
    on_batch: Callable[[int, int], None] | None = None,
    on_chunk: Callable[[int, int], None] | None = None,
) -> tuple[list[list[float]], bool]:
    """Embed collection chunks with local Qwen, or stub vectors if Qwen is down.

    The CLI still calls ``qwen_embed.embed_texts`` directly. The web train path
    uses this helper so a missing local model is logged and the rest of the
    pipeline can still run for a résumé check. Stub vectors are not Qwen
    embeddings.
    """
    if not texts:
        return [], False
    # Match retrieve.normalize_question so a trailing newline on the last
    # document chunk does not produce a different stub hash than the question.
    cleaned = [
        str(text).replace("\r\n", "\n").replace("\r", "\n").strip() for text in texts
    ]
    if qwen_reachable():
        return embed_texts(cleaned, on_batch=on_batch, on_chunk=on_chunk), False
    from corpusfit.embed import embed_texts as stub_embed

    matrix, stub = stub_embed(cleaned, on_chunk=on_chunk)
    if on_batch is not None:
        on_batch(len(cleaned), len(cleaned))
    return matrix.tolist(), stub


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
) -> tuple[int, int]:
    ensure_document_page_count(conn)
    stored_pages = int(page_count) if page_count is not None else _estimate_pages(markdown)
    mark = _param(conn)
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
                f"UPDATE corpus SET last_access = NOW() WHERE id = {mark}",
                (corpus_id,),
            )
        cursor.execute(
            "INSERT INTO documents (filename, corpus_id, markdown, page_count) "
            f"VALUES ({mark}, {mark}, {mark}, {mark})",
            (filename, corpus_id, markdown, stored_pages),
        )
        document_id = int(cursor.lastrowid)
    return corpus_id, document_id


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
            cursor.execute(
                "INSERT INTO chunks (document_id, body, vector_1500, metadata) "
                f"VALUES ({mark}, {mark}, VEC_FromText({mark}), {mark})",
                (
                    document_id,
                    chunk.body,
                    json.dumps(list(vector)),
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
            cursor.execute(f"DELETE FROM documents WHERE id = {mark}", (document_id,))
            if created_corpus_id is not None:
                cursor.execute(
                    f"DELETE FROM corpus WHERE id = {mark}",
                    (created_corpus_id,),
                )
        conn.commit()
    except Exception:
        _safe_rollback(conn)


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
) -> IngestResult:
    if len(chunks) != len(vectors):
        raise IngestError("chunk and embedding counts do not match")
    resolved_corpus_id, document_id = _insert_document_header(
        conn,
        filename,
        markdown,
        corpus_id=corpus_id,
        session_id=session_id,
        page_count=page_count,
    )
    _insert_chunk_batch(conn, document_id, chunks, vectors)
    return IngestResult(
        corpus_id=resolved_corpus_id,
        document_id=document_id,
        filename=filename,
        chunk_count=len(chunks),
    )


def _maybe_convert(source: Path, fallback: str) -> str:
    convert_file = _convert_file()
    if convert_file is None:
        return fallback
    return _normalize_newlines(convert_file(source))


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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m corpusfit.ingest",
        description="Chunk cleaned Markdown, embed with local Qwen, and store the rows.",
    )
    parser.add_argument("inputs", nargs="+", help="Markdown files, or convertible documents")
    parser.add_argument(
        "--document-type",
        choices=("fiction", "nonfiction", "unspecified"),
        default=None,
        help=(
            "Document type preset: fiction (128 tokens), "
            f"unspecified ({DEFAULT_MAX_TOKENS} tokens), or nonfiction (512 tokens)"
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
