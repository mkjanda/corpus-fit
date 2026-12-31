"""HTTP API for embedding, training, projection, collection builds, and retrieval."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import queue
import tempfile
import threading
import time
from pathlib import Path
from typing import Literal

import numpy as np
from fastapi import APIRouter, FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.responses import StreamingResponse
from fastapi.routing import APIRoute
from pydantic import BaseModel, Field
from starlette.exceptions import HTTPException as StarletteHTTPException

from corpusfit import (
    BRITANNICA_CORPUS_ID,
    BRITANNICA_CORPUS_LABEL,
    CORPUS_SOURCE_BRITANNICA,
    CORPUS_SOURCE_USER,
    EMBEDDING_DIM,
    MANIFOLD_DIM,
)
from corpusfit.chunk import parse_chunk_sizes_values, parse_document_types_values
from corpusfit.chunk_preview import preview_chunk_counts
from corpusfit.claude_chat import ClaudeModelError, claude_info, validate_claude_model
from corpusfit.crawl import (
    CRAWL_PAGE_LIMIT,
    CrawlError,
    DEFAULT_MAX_DEPTH,
    DEFAULT_MAX_PAGES,
    DEFAULT_PAGE_TIMEOUT_S,
    MAX_DEPTH,
    MAX_TOTAL_TIMEOUT_S,
    SSRFError,
    crawl_site,
)
from corpusfit.device import selected_device_info
from corpusfit.embed import active_embedding_info, embed_texts
from corpusfit.envfile import env_setting
from corpusfit.fit import FitError
from corpusfit.ingest import (
    IngestError,
    ProtectedCorpusError,
    connect,
    is_protected_corpus_id,
    load_session_corpus,
)
from corpusfit.jobs import (
    JOB_IN_PROGRESS_MESSAGE,
    EmbeddingJob,
    JobCancelled,
    cancel_grace_seconds,
    is_loopback,
    job_registry,
    use_cancel_token,
)
from corpusfit.pca import PCAProjection
from corpusfit.pca_cache import (
    drop_pca_vector_cache,
    pca_vector_cache_info,
    preload_britannica_pca_cache,
)
from corpusfit.pages import PAGE_LIMIT, PageLimitError
from corpusfit.pipeline import (
    ask_collection,
    build_collection,
    increment_collection,
    page_counts_payload,
)
from corpusfit.project import encoder_path, project_vectors
from corpusfit.qwen_chat import chat_model
from corpusfit.qwen_embed import EmbeddingError, qwen_reachable
from corpusfit.retrieve import (
    RetrieveError,
    UnauthorizedCorpusError,
    default_tiered_chunk_threshold,
)
from corpusfit.usage import (
    CorpusAccessError,
    CorpusNotFoundError,
    PageUsageJob,
    clear_session_corpora,
    read_page_usage,
    use_page_usage,
)

logger = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[1]
ENCODER_DIR = Path(os.environ.get("CORPUSFIT_ENCODER_DIR", ROOT / "var" / "encoders"))
DEFAULT_STREAM_HEARTBEAT_SECONDS = 15.0
_UPLOAD_CHUNK_BYTES = 1024 * 1024
_STREAM_HEADERS = {
    "Cache-Control": "no-cache, no-store",
    "X-Accel-Buffering": "no",
}

app = FastAPI(title="CorpusFit Python service", version="0.1.0")


@app.on_event("startup")
def _preload_britannica_vectors() -> None:
    """Load corpus 1 PCA-256 vectors in the background so the first ask is warm."""

    def _run() -> None:
        try:
            preload_britannica_pca_cache()
        except Exception:
            logger.exception("could not preload Britannica PCA-256 vectors")

    threading.Thread(target=_run, daemon=True, name="pca-cache-preload").start()

# Starlette stops parsing at 1,000 files or fields; allow one file per page,
# plus one document_types field each and a few routing fields.
MAX_UPLOAD_FILES = PAGE_LIMIT
MAX_UPLOAD_FIELDS = MAX_UPLOAD_FILES + 16


class _UploadRoute(APIRoute):
    """Parse multipart bodies with the upload limits before FastAPI reads them."""

    def get_route_handler(self):
        handler = super().get_route_handler()

        async def upload_handler(request: Request) -> Response:
            try:
                form = await request.form(
                    max_files=MAX_UPLOAD_FILES, max_fields=MAX_UPLOAD_FIELDS
                )
            except StarletteHTTPException:
                raise
            except Exception as exc:
                raise HTTPException(
                    status_code=400, detail="There was an error parsing the body"
                ) from exc
            try:
                return await handler(request)
            finally:
                await form.close()

        return upload_handler


upload_router = APIRouter(route_class=_UploadRoute)


def stream_heartbeat_seconds() -> float:
    """Return NDJSON keep-alive heartbeat interval in seconds (`0` disables)."""
    raw = env_setting(
        "CORPUSFIT_STREAM_HEARTBEAT_SECONDS",
        str(DEFAULT_STREAM_HEARTBEAT_SECONDS),
    ).strip()
    if not raw:
        return DEFAULT_STREAM_HEARTBEAT_SECONDS
    try:
        value = float(raw)
    except ValueError:
        return DEFAULT_STREAM_HEARTBEAT_SECONDS
    if value < 0 or value != value:  # reject negative / NaN
        return DEFAULT_STREAM_HEARTBEAT_SECONDS
    return value


def _stream_ndjson_events(
    events: queue.Queue[dict | None],
    *,
    heartbeat_interval_s: float | None = None,
):
    """Yield NDJSON lines from ``events``, emitting periodic heartbeats while idle."""
    interval = (
        stream_heartbeat_seconds()
        if heartbeat_interval_s is None
        else float(heartbeat_interval_s)
    )
    started = time.monotonic()
    while True:
        try:
            item = events.get(timeout=interval) if interval > 0 else events.get()
        except queue.Empty:
            yield (
                json.dumps(
                    {
                        "type": "heartbeat",
                        "elapsed_ms": int((time.monotonic() - started) * 1000),
                    }
                )
                + "\n"
            )
            continue
        if item is None:
            break
        yield json.dumps(item) + "\n"


CLIENT_IP_HEADER = "x-corpusfit-client-ip"
SESSION_HEADER = "x-corpusfit-session"
CLEAR_BLOCKED_MESSAGE = (
    "An embedding job is running for this browser session or network. "
    "Wait for it to finish before clearing your corpus."
)
_STREAM_POLL_SECONDS = 0.05


def _client_ip(request: Request) -> str | None:
    """Return the client IP resolved by the Next.js server on this host."""
    peer = request.client.host if request.client else None
    if not is_loopback(peer):
        return peer
    return request.headers.get(CLIENT_IP_HEADER) or None


def _acquire_job(
    request: Request, session_id: str, busy_message: str = JOB_IN_PROGRESS_MESSAGE
) -> EmbeddingJob:
    job = job_registry.acquire(session_id, _client_ip(request))
    if job is None:
        raise HTTPException(status_code=409, detail=busy_message)
    return job


def _page_usage(session_id: str | None, client_ip: str | None):
    try:
        conn = connect()
    except IngestError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    try:
        return read_page_usage(conn, session_id, client_ip)
    except IngestError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    finally:
        conn.close()


def _settle_usage(usage: PageUsageJob) -> None:
    try:
        usage.settle()
    except Exception:
        logger.exception("could not record page usage for an embedding job")


async def _async_ndjson_events(events: queue.Queue[dict | None]):
    interval = stream_heartbeat_seconds()
    started = last_sent = time.monotonic()
    while True:
        lines: list[str] = []
        done = False
        while len(lines) < 256:
            try:
                item = events.get_nowait()
            except queue.Empty:
                break
            if item is None:
                done = True
                break
            lines.append(json.dumps(item) + "\n")
        now = time.monotonic()
        if lines:
            last_sent = now
            yield "".join(lines)
        if done:
            return
        if lines:
            continue
        if interval > 0 and now - last_sent >= interval:
            last_sent = now
            yield json.dumps({"type": "heartbeat", "elapsed_ms": int((now - started) * 1000)}) + "\n"
            continue
        wait = _STREAM_POLL_SECONDS
        if interval > 0:
            wait = min(wait, max(0.001, interval - (now - last_sent)))
        await asyncio.sleep(wait)


class _JobStreamResponse(StreamingResponse):
    """Stream job events and cancel the job if the client disconnects early."""

    def __init__(self, events: queue.Queue[dict | None], job: EmbeddingJob) -> None:
        super().__init__(
            _async_ndjson_events(events),
            media_type="application/x-ndjson",
            headers=_STREAM_HEADERS,
        )
        self.job = job

    async def __call__(self, scope, receive, send) -> None:
        completed = False

        async def _stream() -> None:
            nonlocal completed
            await self.stream_response(send)
            completed = True

        stream_task = asyncio.ensure_future(_stream())
        disconnect_task = asyncio.ensure_future(self.listen_for_disconnect(receive))
        try:
            await asyncio.wait({stream_task, disconnect_task}, return_when=asyncio.FIRST_COMPLETED)
            if stream_task.done() and not stream_task.cancelled():
                error = stream_task.exception()
                if error is not None and not isinstance(error, OSError):
                    raise error
        finally:
            for task in (stream_task, disconnect_task):
                if not task.done():
                    task.cancel()
            await asyncio.gather(stream_task, disconnect_task, return_exceptions=True)
            if not completed:
                self.job.schedule_cancel(cancel_grace_seconds())


def _start_job(
    job: EmbeddingJob,
    run,
    events: queue.Queue[dict | None],
    tmp,
    usage: PageUsageJob,
) -> _JobStreamResponse:
    def worker() -> None:
        try:
            with use_cancel_token(job.token), use_page_usage(usage):
                run()
        finally:
            try:
                tmp.cleanup()
            finally:
                job_registry.release(job)
                events.put(None)

    thread = threading.Thread(target=worker, daemon=True)
    try:
        thread.start()
    except BaseException:
        tmp.cleanup()
        job_registry.release(job)
        raise
    job_registry.start_renewal(job, thread)
    return _JobStreamResponse(events, job)


def _cancelled_event() -> dict:
    return {
        "type": "error",
        "stage": "train",
        "level": "warn",
        "message": "Embedding job cancelled because the client disconnected.",
    }


class EmbedRequest(BaseModel):
    texts: list[str] = Field(min_length=1)
    input_type: Literal["document", "query"] | None = "document"


class TrainRequest(BaseModel):
    collection_id: str
    vectors: list[list[float]]


class ProjectRequest(BaseModel):
    collection_id: str
    vectors: list[list[float]]


class AskRequest(BaseModel):
    question: str
    corpus_id: int | None = None
    session_id: str = ""
    corpus_source: Literal["user", "britannica"] = CORPUS_SOURCE_USER
    claude_model: str | None = None


class ClearRequest(BaseModel):
    session_id: str = Field(min_length=1)
    corpus_id: int | None = Field(default=None, ge=1)


class CrawlRequest(BaseModel):
    url: str
    crawl_same_domain: bool = True
    # Estimated text pages, as counted for PAGE_LIMIT.
    max_pages: int = Field(default=DEFAULT_MAX_PAGES, ge=1, le=CRAWL_PAGE_LIMIT)
    max_depth: int = Field(default=DEFAULT_MAX_DEPTH, ge=0, le=MAX_DEPTH)
    remaining_page_budget: int = Field(default=PAGE_LIMIT, ge=0, le=PAGE_LIMIT)
    page_timeout_s: float = Field(default=DEFAULT_PAGE_TIMEOUT_S, ge=1.0, le=30.0)
    total_timeout_s: float | None = Field(default=None, ge=5.0, le=MAX_TOTAL_TIMEOUT_S)


def _as_matrix(vectors: list[list[float]]) -> np.ndarray:
    matrix = np.asarray(vectors, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] < 1 or matrix.shape[1] < 1:
        raise HTTPException(
            status_code=400,
            detail="vectors must be a non-empty 2D matrix of floats",
        )
    return matrix


def _database_status() -> dict:
    try:
        conn = connect()
        try:
            ping = getattr(conn, "ping", None)
            if callable(ping):
                try:
                    ping(reconnect=False)
                except TypeError:
                    ping()
            else:
                with conn.cursor() as cursor:
                    cursor.execute("SELECT 1")
                    cursor.fetchone()
        finally:
            conn.close()
        return {"reachable": True, "detail": "ok"}
    except Exception as exc:
        return {"reachable": False, "detail": str(exc)}


def _safe_name(filename: str | None) -> str:
    name = Path(filename or "upload.bin").name
    return name or "upload.bin"


async def _save_uploads(files: list[UploadFile], directory: Path) -> list[Path]:
    saved: list[Path] = []
    for upload in files:
        target = directory / _safe_name(upload.filename)
        if target.exists():
            stem = target.stem
            suffix = target.suffix
            index = 2
            while target.exists():
                target = directory / f"{stem}-{index}{suffix}"
                index += 1
        with target.open("wb") as handle:
            while True:
                chunk = await upload.read(_UPLOAD_CHUNK_BYTES)
                if not chunk:
                    break
                handle.write(chunk)
        saved.append(target)
    return saved


@app.get("/health")
def health() -> dict:
    database = _database_status()
    qwen_up = qwen_reachable()
    embed_info = active_embedding_info(qwen_is_reachable=qwen_up)
    claude = claude_info()
    return {
        "ok": True,
        "embedding_dim": embed_info["dim"],
        "embedding_provider": embed_info["provider"],
        "embedding_model": embed_info["model"],
        "voyage": embed_info["voyage"],
        "manifold_dim": MANIFOLD_DIM,
        "pca_chunk_threshold": default_tiered_chunk_threshold(),
        "encoder_dir": str(ENCODER_DIR),
        "pca_vector_cache": pca_vector_cache_info(),
        "qwen_reachable": qwen_up,
        "qwen_chat_model": chat_model(),
        "claude": claude,
        "chat_provider": "claude" if claude["configured"] else "qwen",
        "chat_model": claude["model"] if claude["configured"] else chat_model(),
        "database": database,
        "compute": selected_device_info(),
    }


@app.post("/embed")
def embed(payload: EmbedRequest) -> dict:
    try:
        matrix, stub = embed_texts(payload.texts, input_type=payload.input_type)
    except EmbeddingError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=501, detail=str(exc)) from exc
    return {
        "dim": int(matrix.shape[1]),
        "stub": stub,
        "vectors": matrix.tolist(),
    }


@app.post("/train")
def train(payload: TrainRequest) -> dict:
    """Fit a PCA-256 projection on the supplied full-dimension vectors.

    This HTTP path does not touch MariaDB; ``python -m corpusfit.fit`` reads
    stored chunk embeddings and writes ``chunks.vector_256``.
    """
    cleaned_id = payload.collection_id.strip()
    if cleaned_id.isdigit() and is_protected_corpus_id(int(cleaned_id)):
        raise HTTPException(
            status_code=403,
            detail=(
                f"Corpus {BRITANNICA_CORPUS_ID} ({BRITANNICA_CORPUS_LABEL}) is "
                "read-only and its encoder cannot be overwritten."
            ),
        )
    matrix = _as_matrix(payload.vectors)
    try:
        model = PCAProjection.fit(matrix)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    loss = model.reconstruction_loss(matrix)
    path = encoder_path(ENCODER_DIR, payload.collection_id)
    model.save_encoder(path)
    if cleaned_id.isdigit():
        drop_pca_vector_cache(int(cleaned_id))
    return {
        "collection_id": payload.collection_id,
        "embedding_dim": model.input_dim,
        "reconstruction_loss": loss,
        "encoder_saved": True,
        "manifold_dim": MANIFOLD_DIM,
    }


@app.post("/project")
def project(payload: ProjectRequest) -> dict:
    """Project full-dimension vectors through a previously saved collection encoder."""
    matrix = _as_matrix(payload.vectors)
    path = encoder_path(ENCODER_DIR, payload.collection_id)
    try:
        projected = project_vectors(path, matrix)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "collection_id": payload.collection_id,
        "dim": MANIFOLD_DIM,
        "vectors": projected.tolist(),
    }


@upload_router.post("/pages")
async def pages(files: list[UploadFile] = File(...)) -> dict:
    """Count PDF pages and estimate pages for Word, text, and .tab uploads."""
    if not files:
        raise HTTPException(status_code=400, detail="upload at least one file")
    with tempfile.TemporaryDirectory(prefix="corpusfit-pages-") as tmp:
        paths = await _save_uploads(files, Path(tmp))
        try:
            return page_counts_payload(paths)
        except PageLimitError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc


@upload_router.post("/chunk-counts")
async def chunk_counts(files: list[UploadFile] = File(...)) -> dict:
    """Count the chunks each uploaded document would produce at 128 tokens."""
    if not files:
        raise HTTPException(status_code=400, detail="upload at least one file")
    with tempfile.TemporaryDirectory(prefix="corpusfit-chunks-") as tmp:
        paths = await _save_uploads(files, Path(tmp))
        rows = await asyncio.to_thread(preview_chunk_counts, paths)
    for row, upload in zip(rows, files):
        row["filename"] = _safe_name(upload.filename)
    return {"files": rows, "threshold": default_tiered_chunk_threshold()}


@app.post("/crawl")
def crawl_route(payload: CrawlRequest, request: Request) -> dict:
    """Crawl within the pages left in the caller's allowance."""
    session_id = (request.headers.get(SESSION_HEADER) or "").strip()
    client_ip = _client_ip(request)
    if session_id or client_ip:
        usage = _page_usage(session_id, client_ip)
        if usage.remaining < 1:
            raise HTTPException(
                status_code=400,
                detail=f"You have used all {usage.limit} pages of your allowance.",
            )
        payload = payload.model_copy(
            update={"remaining_page_budget": min(payload.remaining_page_budget, usage.remaining)}
        )
    return crawl_http(payload)


def crawl_http(payload: CrawlRequest) -> dict:
    """Extract readable Markdown from a URL and optionally BFS-crawl same-domain links."""
    try:
        result = crawl_site(
            payload.url,
            crawl_same_domain=payload.crawl_same_domain,
            max_pages=payload.max_pages,
            max_depth=payload.max_depth,
            remaining_page_budget=payload.remaining_page_budget,
            page_timeout_s=payload.page_timeout_s,
            total_timeout_s=payload.total_timeout_s,
        )
    except SSRFError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except CrawlError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"crawl failed: {exc}") from exc
    return result.to_dict()


def _parse_document_types_form(
    raw_values: list[str] | None,
    file_count: int,
) -> list[str]:
    try:
        return parse_document_types_values(raw_values, file_count)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _chunk_sizes_kwargs(
    raw_values: list[str] | None,
    document_types: list[str],
) -> dict[str, list[int]]:
    if not raw_values:
        return {}
    try:
        return {"chunk_sizes": parse_chunk_sizes_values(raw_values, document_types)}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/collections/session")
def collections_session(session_id: str = "") -> dict:
    """Return the corpus owned by ``session_id``, pruning expired collections first."""
    cleaned = (session_id or "").strip()
    if not cleaned:
        return {"ok": True, "has_session": False, "corpus": None}
    try:
        conn = connect()
    except IngestError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    try:
        corpus = load_session_corpus(conn, cleaned, encoder_dir=ENCODER_DIR)
    finally:
        conn.close()
    return {"ok": True, "has_session": True, "corpus": corpus}


@app.get("/page-usage")
def page_usage(request: Request, session_id: str = "") -> dict:
    """Return the pages this session and client network have consumed."""
    usage = _page_usage((session_id or "").strip(), _client_ip(request))
    return {"ok": True, **usage.to_dict()}


@app.post("/collections/clear")
def collections_clear(payload: ClearRequest, request: Request) -> dict:
    """Delete the caller's corpora. Consumed pages stay consumed."""
    if payload.corpus_id is not None and is_protected_corpus_id(payload.corpus_id):
        raise HTTPException(
            status_code=403,
            detail=(
                f"Corpus {payload.corpus_id} ({BRITANNICA_CORPUS_LABEL}) is read-only "
                "and cannot be cleared."
            ),
        )
    # Holding the job lock keeps embedding jobs out while the corpus is removed.
    job = _acquire_job(request, payload.session_id, CLEAR_BLOCKED_MESSAGE)
    try:
        conn = connect()
        try:
            cleared, usage = clear_session_corpora(
                conn,
                payload.session_id,
                _client_ip(request),
                corpus_id=payload.corpus_id,
                encoder_dir=ENCODER_DIR,
            )
        finally:
            conn.close()
    except (ProtectedCorpusError, CorpusAccessError) as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except CorpusNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except IngestError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    finally:
        job_registry.release(job)
    return {"ok": True, "cleared": cleared, "usage": usage.to_dict()}


@upload_router.post("/collections/build")
async def collections_build(
    request: Request,
    session_id: str = Form(...),
    files: list[UploadFile] = File(...),
    document_types: list[str] | None = Form(default=None),
    chunk_sizes: list[str] | None = Form(default=None),
) -> StreamingResponse:
    """Ingest uploaded documents and train one collection, streaming NDJSON."""
    if not files:
        raise HTTPException(status_code=400, detail="upload at least one file")
    resolved_types = _parse_document_types_form(document_types, len(files))
    size_kwargs = _chunk_sizes_kwargs(chunk_sizes, resolved_types)

    job = _acquire_job(request, session_id)
    try:
        tmp = tempfile.TemporaryDirectory(prefix="corpusfit-build-")
        try:
            paths = await _save_uploads(files, Path(tmp.name))
        except BaseException:
            tmp.cleanup()
            raise
    except BaseException:
        job_registry.release(job)
        raise

    events: queue.Queue[dict | None] = queue.Queue()
    usage = PageUsageJob(session_id, _client_ip(request))

    def on_progress(event: dict) -> None:
        events.put(event)

    def run() -> None:
        try:
            result = build_collection(
                paths,
                session_id=session_id,
                document_types=resolved_types,
                **size_kwargs,
                on_progress=on_progress,
            )
            _settle_usage(usage)
            events.put(
                {
                    "type": "done",
                    "stage": "project",
                    "level": "info",
                    "percent": 100,
                    "message": f"Training finished for collection {result.corpus_id}.",
                    "corpus_id": result.corpus_id,
                    "document_count": result.document_count,
                    "chunk_count": result.chunk_count,
                    "page_count": result.page_count,
                    "reconstruction_loss": result.reconstruction_loss,
                    "stats": getattr(result, "stats", None) or {},
                    "duplicates": getattr(result, "duplicates", None) or {},
                    "stub_embeddings": result.stub_embeddings,
                    "embedding_provider": result.embedding_provider,
                    "embedding_model": result.embedding_model,
                    "embedding_dim": result.embedding_dim,
                    "elapsed_ms": result.elapsed_ms,
                }
            )
        except JobCancelled:
            _settle_usage(usage)
            events.put(_cancelled_event())
        except (PageLimitError, IngestError, EmbeddingError, FitError, RetrieveError) as exc:
            _settle_usage(usage)
            events.put(
                {
                    "type": "error",
                    "stage": "train",
                    "level": "error",
                    "message": str(exc),
                }
            )
        except Exception as exc:
            _settle_usage(usage)
            events.put(
                {
                    "type": "error",
                    "stage": "train",
                    "level": "error",
                    "message": f"training failed: {exc}",
                }
            )

    return _start_job(job, run, events, tmp, usage)


@upload_router.post("/collections/increment")
async def collections_increment(
    request: Request,
    session_id: str = Form(...),
    corpus_id: int = Form(...),
    files: list[UploadFile] = File(...),
    document_types: list[str] | None = Form(default=None),
    chunk_sizes: list[str] | None = Form(default=None),
) -> StreamingResponse:
    """Add documents to a trained collection and fine-tune, streaming NDJSON."""
    if not files:
        raise HTTPException(status_code=400, detail="upload at least one file")
    if corpus_id < 1:
        raise HTTPException(status_code=400, detail="corpus_id is required")
    if is_protected_corpus_id(corpus_id):
        raise HTTPException(
            status_code=403,
            detail=(
                f"Corpus {corpus_id} ({BRITANNICA_CORPUS_LABEL}) is read-only "
                "and cannot be modified."
            ),
        )
    resolved_types = _parse_document_types_form(document_types, len(files))
    size_kwargs = _chunk_sizes_kwargs(chunk_sizes, resolved_types)

    job = _acquire_job(request, session_id)
    try:
        tmp = tempfile.TemporaryDirectory(prefix="corpusfit-increment-")
        try:
            paths = await _save_uploads(files, Path(tmp.name))
        except BaseException:
            tmp.cleanup()
            raise
    except BaseException:
        job_registry.release(job)
        raise

    events: queue.Queue[dict | None] = queue.Queue()
    usage = PageUsageJob(session_id, _client_ip(request))

    def on_progress(event: dict) -> None:
        events.put(event)

    def run() -> None:
        try:
            result = increment_collection(
                paths,
                corpus_id=corpus_id,
                session_id=session_id,
                document_types=resolved_types,
                **size_kwargs,
                on_progress=on_progress,
            )
            _settle_usage(usage)
            events.put(
                {
                    "type": "done",
                    "stage": "project",
                    "level": "info",
                    "percent": 100,
                    "message": (
                        f"Incremental training finished for collection {result.corpus_id}."
                    ),
                    "corpus_id": result.corpus_id,
                    "document_count": result.document_count,
                    "chunk_count": result.chunk_count,
                    "page_count": result.page_count,
                    "reconstruction_loss": result.reconstruction_loss,
                    "stats": getattr(result, "stats", None) or {},
                    "duplicates": getattr(result, "duplicates", None) or {},
                    "stub_embeddings": result.stub_embeddings,
                    "embedding_provider": result.embedding_provider,
                    "embedding_model": result.embedding_model,
                    "embedding_dim": result.embedding_dim,
                    "elapsed_ms": result.elapsed_ms,
                }
            )
        except JobCancelled:
            _settle_usage(usage)
            events.put(_cancelled_event())
        except (PageLimitError, IngestError, EmbeddingError, FitError, RetrieveError) as exc:
            _settle_usage(usage)
            events.put(
                {
                    "type": "error",
                    "stage": "train",
                    "level": "error",
                    "message": str(exc),
                }
            )
        except Exception as exc:
            _settle_usage(usage)
            events.put(
                {
                    "type": "error",
                    "stage": "train",
                    "level": "error",
                    "message": f"incremental training failed: {exc}",
                }
            )

    return _start_job(job, run, events, tmp, usage)


@app.post("/retrieve")
@app.post("/ask")
def retrieve_http(payload: AskRequest, request: Request) -> dict:
    """Retrieve ranked passages and rewrite the answer with Claude or local Qwen chat."""
    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="A question is required.")
    try:
        if payload.claude_model:
            validate_claude_model(payload.claude_model)
        result = ask_collection(
            question,
            payload.corpus_id,
            session_id=payload.session_id,
            corpus_source=payload.corpus_source,
        )
        if (
            payload.corpus_source == CORPUS_SOURCE_USER
            and payload.session_id
            and request.headers.get(SESSION_HEADER)
        ):
            _refresh_page_usage(payload.session_id, _client_ip(request))
        return result
    except ClaudeModelError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except UnauthorizedCorpusError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except ProtectedCorpusError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except RetrieveError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except IngestError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"retrieval failed: {exc}") from exc


def _refresh_page_usage(session_id: str, client_ip: str | None) -> None:
    """Keep page usage alive as long as the corpus being queried."""
    try:
        conn = connect()
        try:
            read_page_usage(conn, session_id, client_ip)
        finally:
            conn.close()
    except Exception:
        logger.warning("could not refresh page usage", exc_info=True)


app.include_router(upload_router)
