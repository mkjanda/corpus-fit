"""Build one user collection: convert, chunk, embed, train, and project.

The HTTP train endpoint calls this module and streams progress events. Each
collection is stored as its own corpus and never mixed with Britannica or
another session's documents.
"""

from __future__ import annotations

from itertools import groupby
import logging
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence

from corpusfit import (
    BRITANNICA_CORPUS_ID,
    BRITANNICA_CORPUS_LABEL,
    CORPUS_SOURCE_BRITANNICA,
    CORPUS_SOURCE_USER,
    EMBEDDING_DIM,
    MANIFOLD_DIM,
    VALID_CORPUS_SOURCES,
)
from corpusfit.chunk import (
    DEFAULT_DOCUMENT_TYPE,
    document_type_label,
    estimate_chunk_count,
    iter_chunks,
    max_tokens_for_document_type,
    normalize_chunk_size,
    normalize_document_type,
)
from corpusfit.dedupe import DocumentPlan, DuplicateDetector, DuplicateReport
from corpusfit.embed import active_embedding_info
from corpusfit.fit import FitError, encoder_dir, fine_tune_corpus, fit_corpus
from corpusfit.ingest import (
    IngestError,
    ProtectedCorpusError,
    assert_mutable_corpus_id,
    connect,
    corpus_document_count,
    corpus_session_id,
    corpus_stored_page_count,
    delete_documents,
    delete_session_corpus,
    touch_corpus_last_access,
    ensure_chunks_vector_full,
    ensure_connection,
    ensure_document_page_count,
    ingest_markdown,
    is_protected_corpus_id,
    iter_corpus_chunk_texts,
    load_cleaned_markdown,
    pipeline_embed_texts,
)
from corpusfit.jobs import JobCancelled, check_cancelled
from corpusfit.metrics import (
    elapsed_ms as _stats_elapsed_ms,
    ready_suffix,
    refresh_retrieval_summary,
    stats_of,
)
from corpusfit.pages import (
    PAGE_LIMIT,
    PageCount,
    PageLimitError,
    enforce_combined_page_limit,
    enforce_page_limit,
    measure_files,
)
from corpusfit.project import encoder_path
from corpusfit.claude_chat import (
    claude_configured,
    rewrite_with_claude,
    validate_claude_model,
)
from corpusfit.qwen_chat import rewrite_from_passages
from corpusfit.qwen_embed import qwen_reachable
from corpusfit.retrieve import (
    PCA_RETRIEVAL_PATH,
    RetrieveError,
    UnauthorizedCorpusError,
    retrieve,
    result_to_dict,
)
from corpusfit.usage import check_page_usage

ProgressFn = Callable[[dict], None]
logger = logging.getLogger(__name__)


def _discard_cancelled_work(conn, cleanup: Callable[[object], None]):
    """Run ``cleanup`` on a live connection and return the connection used."""
    try:
        conn = ensure_connection(conn)
        cleanup(conn)
    except Exception:
        logger.exception("could not clean up a cancelled embedding job")
    return conn


@dataclass(frozen=True)
class BuildResult:
    corpus_id: int
    document_count: int
    chunk_count: int
    page_count: int
    reconstruction_loss: float
    stub_embeddings: bool
    elapsed_ms: int
    embedding_provider: str = "stub"
    embedding_model: str = "stub"
    embedding_dim: int = EMBEDDING_DIM
    stats: dict = field(default_factory=dict, repr=False, compare=False)
    duplicates: dict = field(default_factory=dict, repr=False, compare=False)


def _voyage_project_suffix(voyage: object) -> str:
    if not isinstance(voyage, dict):
        return ""
    name = voyage.get("project_name")
    project_id = voyage.get("project_id")
    if name and project_id:
        return f" · project {name} ({project_id})"
    if name:
        return f" · project {name}"
    if project_id:
        return f" · project {project_id}"
    return ""


def _emit_embed_provider_status(
    on_progress: ProgressFn | None,
    embed_info: dict[str, object],
    *,
    subject: str,
) -> None:
    provider = str(embed_info.get("provider") or "stub")
    model = str(embed_info.get("model") or "stub")
    dim = int(embed_info.get("dim") or EMBEDDING_DIM)
    if provider == "voyage":
        suffix = _voyage_project_suffix(embed_info.get("voyage"))
        _emit(
            on_progress,
            type="log",
            stage="embed",
            level="info",
            message=(
                f"Voyage AI embeddings active ({model}, {dim}-d{suffix}). "
                f"{subject} will use Voyage."
            ),
        )
    elif provider == "qwen":
        _emit(
            on_progress,
            type="log",
            stage="embed",
            level="info",
            message=f"Local Qwen is reachable. {subject} will use the real model.",
        )
    else:
        _emit(
            on_progress,
            type="log",
            stage="embed",
            level="warn",
            message=(
                "Local Qwen is not reachable at 127.0.0.1:11434. "
                f"{subject} will use deterministic stub embeddings."
            ),
        )


def _emit(on_progress: ProgressFn | None, **event) -> None:
    if on_progress is not None:
        on_progress(event)


def _emit_fit_event(on_progress: ProgressFn | None, event: dict) -> None:
    stage = event.get("stage") or "train"
    level = event.get("level")
    if level not in ("error", "warn", "info", "debug"):
        level = "info" if stage == "project" and "stats" not in event else "debug"
    extra = {"stats": event["stats"]} if isinstance(event.get("stats"), dict) else {}
    _emit(
        on_progress,
        type="progress" if "stats" not in extra and stage == "project" else "log",
        stage=stage,
        level=level,
        percent=80 if stage == "project" else 55,
        message=str(event.get("message") or "Training…"),
        **extra,
    )


def _embed_chunks(texts: Sequence[str]) -> list[list[float]]:
    vectors, _stub = pipeline_embed_texts(texts)
    return vectors


def _estimate_file_chunks(
    path: Path,
    count: PageCount,
    doc_type: str | None,
    max_tokens: int | None = None,
) -> int:
    chars = int(getattr(count, "characters", 0) or 0)
    if chars <= 0 and path.is_file():
        try:
            chars = path.stat().st_size
        except OSError:
            chars = 0
    return estimate_chunk_count(chars, max_tokens=max_tokens, document_type=doc_type)


class _EmbeddingProgressTracker:
    """Emit immediate estimated per-chunk progress and finalize with exact totals."""

    def __init__(
        self,
        per_file_estimates: list[int],
        on_progress: ProgressFn | None,
    ) -> None:
        self._per_file_estimates = list(per_file_estimates)
        self._on_progress = on_progress
        self._estimated_total = max(0, sum(self._per_file_estimates))
        self._completed = 0

    def emit_start(self, filename: str | None = None) -> None:
        if self._on_progress is None or self._estimated_total <= 0:
            return
        payload: dict[str, object] = {
            "type": "progress",
            "stage": "embedding",
            "completed": 0,
            "total": self._estimated_total,
            "estimated": True,
            "percent": 10,
        }
        if filename:
            payload["filename"] = filename
        _emit(self._on_progress, **payload)

    def refine_file_estimate(
        self,
        index: int,
        char_count: int,
        doc_type: str | None,
        max_tokens: int | None = None,
    ) -> None:
        refined = estimate_chunk_count(char_count, max_tokens=max_tokens, document_type=doc_type)
        self._per_file_estimates[index] = refined
        summed = sum(self._per_file_estimates)
        floor = self._completed + (1 if refined > 0 else 0)
        self._estimated_total = max(floor, summed)

    def record_file_done(self, index: int, actual_chunks: int) -> None:
        self._per_file_estimates[index] = max(0, int(actual_chunks))
        self._completed = max(
            self._completed, sum(self._per_file_estimates[: index + 1])
        )
        self._estimated_total = max(self._completed, sum(self._per_file_estimates))

    def make_embed_fn(self, filename: str):
        if self._on_progress is None:
            return _embed_chunks

        def _embed(texts: Sequence[str]) -> list[list[float]]:
            batch_start = self._completed

            def _on_chunk(done_in_batch: int, _batch_total: int) -> None:
                completed = batch_start + done_in_batch
                self._completed = completed
                if completed > self._estimated_total:
                    self._estimated_total = max(
                        completed, int(math.ceil(completed * 1.15))
                    )
                effective_total = max(1, self._estimated_total)
                overall_pct = min(54, 10 + int(44 * completed / effective_total))
                # Structured per-chunk progress event without `message` so the UI
                # progress bar increments smoothly without flooding the Developer Log.
                _emit(
                    self._on_progress,
                    type="progress",
                    stage="embedding",
                    completed=completed,
                    total=effective_total,
                    estimated=True,
                    percent=overall_pct,
                    filename=filename,
                )

            vectors, _stub = pipeline_embed_texts(texts, on_chunk=_on_chunk)
            self._completed = batch_start + len(vectors)
            return vectors

        return _embed

    def finish(self, exact_total: int, filename: str | None = None) -> None:
        if self._on_progress is None or exact_total <= 0:
            return
        payload: dict[str, object] = {
            "type": "progress",
            "stage": "embedding",
            "completed": exact_total,
            "total": exact_total,
            "estimated": False,
            "percent": 54,
        }
        if filename:
            payload["filename"] = filename
        _emit(self._on_progress, **payload)


def _make_embed_fn(
    filename: str,
    completed_offset: int,
    total_chunks: int,
    on_progress: ProgressFn | None,
    *,
    estimated: bool = False,
):
    if on_progress is None:
        return _embed_chunks

    doc_completed = 0

    def _embed(texts: Sequence[str]) -> list[list[float]]:
        nonlocal doc_completed
        batch_start = doc_completed

        def _on_chunk(done_in_batch: int, _batch_total: int) -> None:
            nonlocal doc_completed
            doc_completed = batch_start + done_in_batch
            effective_total = max(total_chunks, completed_offset + doc_completed)
            if effective_total <= 0:
                return
            completed = min(effective_total, completed_offset + doc_completed)
            overall_pct = min(54, 10 + int(44 * completed / effective_total))
            # Structured per-chunk progress event without `message` so the UI
            # progress bar increments smoothly without flooding the Developer Log.
            _emit(
                on_progress,
                type="progress",
                stage="embedding",
                completed=completed,
                total=effective_total,
                estimated=estimated,
                percent=overall_pct,
                filename=filename,
            )

        vectors, _stub = pipeline_embed_texts(texts, on_chunk=_on_chunk)
        doc_completed = batch_start + len(vectors)
        return vectors

    return _embed


def _load_or_reuse_markdown(path: Path, count: PageCount) -> tuple[str, str]:
    cached = getattr(count, "markdown", None)
    if cached is not None:
        return path.name, cached
    return load_cleaned_markdown(path)


def _resolve_document_types(
    paths: Sequence[Path],
    document_types: Sequence[str | None] | None,
) -> list[str]:
    if document_types is None:
        return [DEFAULT_DOCUMENT_TYPE] * len(paths)
    if len(document_types) != len(paths):
        raise IngestError(
            f"document_types count ({len(document_types)}) does not match file count ({len(paths)})"
        )
    resolved: list[str] = []
    for raw in document_types:
        try:
            resolved.append(normalize_document_type(raw))
        except ValueError as exc:
            raise IngestError(str(exc)) from exc
    return resolved


def _resolve_chunk_sizes(
    document_types: Sequence[str],
    chunk_sizes: Sequence[int | None] | None,
) -> list[int]:
    if chunk_sizes is None:
        return [max_tokens_for_document_type(doc_type) for doc_type in document_types]
    if len(chunk_sizes) != len(document_types):
        raise IngestError(
            f"chunk_sizes count ({len(chunk_sizes)}) does not match file count ({len(document_types)})"
        )
    resolved: list[int] = []
    for raw, doc_type in zip(chunk_sizes, document_types):
        try:
            resolved.append(
                max_tokens_for_document_type(doc_type) if raw is None else normalize_chunk_size(raw)
            )
        except ValueError as exc:
            raise IngestError(str(exc)) from exc
    return resolved


@dataclass
class _PreparedDocument:
    filename: str
    markdown: str
    convert_ms: int
    plan: DocumentPlan
    max_tokens: int


def _prepare_documents(
    paths: Sequence[Path],
    counts: Sequence[PageCount],
    document_types: Sequence[str],
    chunk_sizes: Sequence[int],
    on_progress: ProgressFn | None,
    *,
    stored: tuple[object, int] | None = None,
) -> tuple[list[_PreparedDocument], DuplicateReport]:
    """Convert every upload and mark duplicate chunks before any embedding."""
    _emit(
        on_progress,
        type="progress",
        stage="dedupe",
        level="info",
        percent=10,
        message=f"Checking {len(paths)} file(s) for duplicate content.",
    )
    detector = DuplicateDetector()
    if stored is not None:
        conn, corpus_id = stored
        rows = iter_corpus_chunk_texts(conn, corpus_id)
        for _document_id, group in groupby(rows, key=lambda row: row[0]):
            detector.add_stored_document(row[1:] for row in group)

    prepared: list[_PreparedDocument] = []
    for path, count, doc_type, size in zip(paths, counts, document_types, chunk_sizes):
        check_cancelled()
        convert_started = time.perf_counter()
        filename, markdown = _load_or_reuse_markdown(path, count)
        cleaned = markdown.replace("\r\n", "\n").replace("\r", "\n")
        convert_ms = int((time.perf_counter() - convert_started) * 1000)
        plan = detector.plan_document(cleaned, doc_type, max_tokens=size)
        prepared.append(_PreparedDocument(filename, cleaned, convert_ms, plan, size))

    report = detector.report()
    if report.rejected:
        raise IngestError(report.rejection_message())
    _emit(
        on_progress,
        type="log",
        stage="dedupe",
        level="info",
        message=report.summary(),
        duplicates=report.to_dict(),
    )
    return prepared, report


def _dedupe_ingest_kwargs(document: _PreparedDocument, doc_type: str) -> dict:
    if not document.plan.skipped:
        return {}
    chunks = iter_chunks(document.markdown, max_tokens=document.max_tokens, document_type=doc_type)
    return {"precomputed_chunks": document.plan.keep(chunks)}


def _skip_duplicate_document(
    document: _PreparedDocument,
    index: int,
    tracker: _EmbeddingProgressTracker,
    on_progress: ProgressFn | None,
) -> bool:
    if not document.plan.fully_duplicate:
        return False
    tracker.record_file_done(index, 0)
    _emit(
        on_progress,
        type="log",
        stage="dedupe",
        level="info",
        message=f"Skipped {document.filename}: all {document.plan.chunk_count} chunks are duplicates.",
    )
    document.markdown = ""
    return True


def build_collection(
    paths: Sequence[Path],
    *,
    session_id: str,
    document_types: Sequence[str | None] | None = None,
    chunk_sizes: Sequence[int | None] | None = None,
    on_progress: ProgressFn | None = None,
) -> BuildResult:
    """Ingest uploaded files into one corpus, then train and project it."""
    started = time.perf_counter()
    if not paths:
        raise IngestError("upload at least one document before training")
    if not session_id:
        raise IngestError("a session id is required to train a user collection")
    resolved_types = _resolve_document_types(paths, document_types)
    resolved_sizes = _resolve_chunk_sizes(resolved_types, chunk_sizes)

    _emit(
        on_progress,
        type="progress",
        stage="ingest",
        level="info",
        percent=4,
        message=f"Checking page counts for {len(paths)} file(s).",
    )
    counts, total_pages = measure_files(list(paths), keep_markdown=True)
    for item in counts:
        _emit(
            on_progress,
            type="log",
            stage="ingest",
            level="debug",
            message=f"{item.filename}: {item.detail}",
        )
    try:
        enforce_page_limit(total_pages)
        check_page_usage(total_pages)
    except PageLimitError as exc:
        _emit(
            on_progress,
            type="log",
            stage="ingest",
            level="error",
            message=str(exc),
        )
        raise

    _emit(
        on_progress,
        type="progress",
        stage="ingest",
        level="info",
        percent=10,
        message=f"Page check passed: {total_pages} of {PAGE_LIMIT} pages.",
    )

    prepared, duplicates = _prepare_documents(paths, counts, resolved_types, resolved_sizes, on_progress)
    skipped_pages = sum(
        int(counts[i].pages or 0) for i, doc in enumerate(prepared) if doc.plan.fully_duplicate
    )
    total_pages -= skipped_pages

    embed_info = active_embedding_info(qwen_is_reachable=qwen_reachable)
    stub_used = bool(embed_info["stub"])
    embed_dim = int(embed_info["dim"])
    embed_provider = str(embed_info["provider"])
    embed_model = str(embed_info["model"])
    _emit_embed_provider_status(on_progress, embed_info, subject="Chunk embeddings")

    conn = connect()
    ensure_document_page_count(conn)
    ensure_chunks_vector_full(conn)
    corpus_id: int | None = None
    chunk_count = 0
    try:
        per_file_estimates = [
            _estimate_file_chunks(path, counts[i], resolved_types[i], resolved_sizes[i])
            for i, path in enumerate(paths)
        ]
        tracker = _EmbeddingProgressTracker(per_file_estimates, on_progress)
        tracker.emit_start(paths[0].name)

        def _on_ingest_log(message: str) -> None:
            _emit(
                on_progress,
                type="log",
                stage="ingest",
                level="info",
                message=message,
            )

        last_filename: str | None = None
        for index, path in enumerate(paths):
            check_cancelled()
            doc_type = resolved_types[index]
            document = prepared[index]
            if _skip_duplicate_document(document, index, tracker, on_progress):
                continue
            _emit(
                on_progress,
                type="progress",
                stage="ingest",
                level="info",
                percent=10,
                message=f"Converting and streaming {path.name} ({index + 1}/{len(paths)}).",
            )
            filename, cleaned, convert_ms = document.filename, document.markdown, document.convert_ms
            target_tokens = document.max_tokens
            tracker.refine_file_estimate(index, len(cleaned), doc_type, target_tokens)
            _emit(
                on_progress,
                type="log",
                stage="ingest",
                level="debug",
                message=(
                    f"Converted {filename} to {len(cleaned)} characters of Markdown "
                    f"in {convert_ms} ms."
                ),
            )
            type_label = document_type_label(doc_type)
            embed_started = time.perf_counter()
            conn = ensure_connection(conn)
            result = ingest_markdown(
                cleaned,
                filename,
                max_tokens=target_tokens,
                document_type=doc_type,
                connection=conn,
                corpus_id=corpus_id,
                session_id=session_id,
                embed_fn=tracker.make_embed_fn(filename),
                page_count=counts[index].pages,
                on_log=_on_ingest_log,
                **_dedupe_ingest_kwargs(document, doc_type),
            )
            embed_ms = int((time.perf_counter() - embed_started) * 1000)
            corpus_id = result.corpus_id
            chunk_count += result.chunk_count
            last_filename = filename
            tracker.record_file_done(index, result.chunk_count)
            _emit(
                on_progress,
                type="log",
                stage="embed",
                level="info",
                message=(
                    f"{filename}: corpus {corpus_id}, {result.chunk_count} chunks "
                    f"({type_label}, {target_tokens} tokens, 25% overlap) "
                    f"embedded in {embed_ms} ms."
                ),
            )
            document.markdown = ""
            del cleaned
        tracker.finish(chunk_count, last_filename)
        check_cancelled()
        if corpus_id is None:
            raise IngestError("ingestion produced no corpus")
        if chunk_count == 0:
            raise IngestError("uploaded documents produced no chunks to train on")

        _emit(
            on_progress,
            type="progress",
            stage="train",
            level="info",
            percent=55,
            message=(
                f"Fitting the {embed_dim}->{MANIFOLD_DIM} PCA projection on "
                f"{chunk_count} chunks."
            ),
        )

        def on_fit(event: dict) -> None:
            _emit_fit_event(on_progress, event)

        fit_started = time.perf_counter()
        conn = ensure_connection(conn)
        fit_result = fit_corpus(
            corpus_id,
            connection=conn,
            on_progress=on_fit,
        )
        fit_ms = int((time.perf_counter() - fit_started) * 1000)
        elapsed_ms = int((time.perf_counter() - started) * 1000)
        fit_stats = stats_of(fit_result)
        _emit(
            on_progress,
            type="progress",
            stage="project",
            level="info",
            percent=100,
            message=(
                f"Collection {corpus_id} is ready. Reconstruction loss "
                f"{fit_result.reconstruction_loss:.6f}. Fit and project took {fit_ms} ms."
                f"{ready_suffix(fit_stats)}"
            ),
        )
        return BuildResult(
            corpus_id=corpus_id,
            document_count=len(paths) - duplicates.skipped_documents,
            chunk_count=fit_result.chunk_count,
            page_count=total_pages,
            reconstruction_loss=fit_result.reconstruction_loss,
            stub_embeddings=stub_used,
            elapsed_ms=elapsed_ms,
            embedding_provider=embed_provider,
            embedding_model=embed_model,
            embedding_dim=embed_dim,
            stats=fit_stats,
            duplicates=duplicates.to_dict(),
        )
    except JobCancelled:
        if corpus_id is not None:
            partial_id = corpus_id
            conn = _discard_cancelled_work(
                conn,
                lambda active: delete_session_corpus(
                    active, partial_id, session_id=session_id, encoder_dir=encoder_dir()
                ),
            )
        raise
    finally:
        conn.close()


def increment_collection(
    paths: Sequence[Path],
    *,
    corpus_id: int,
    session_id: str,
    document_types: Sequence[str | None] | None = None,
    chunk_sizes: Sequence[int | None] | None = None,
    on_progress: ProgressFn | None = None,
) -> BuildResult:
    """Add documents to a trained corpus and refit its PCA-256 projection.

    Existing documents and chunks stay. New files are converted, chunked, and
    embedded under the same ``corpus_id``. The projection is refit on all
    chunks. If it changes, every chunk in the corpus is re-projected to 256-d.
    """
    started = time.perf_counter()
    if not paths:
        raise IngestError("upload at least one new document before incremental training")
    if not session_id:
        raise IngestError("a session id is required to train a user collection")
    if corpus_id < 1:
        raise IngestError("a trained collection id is required for incremental training")
    assert_mutable_corpus_id(corpus_id, action="modified by incremental training")
    resolved_types = _resolve_document_types(paths, document_types)
    resolved_sizes = _resolve_chunk_sizes(resolved_types, chunk_sizes)

    _emit(
        on_progress,
        type="progress",
        stage="ingest",
        level="info",
        percent=4,
        message=f"Checking page counts for {len(paths)} new file(s).",
    )
    counts, new_pages = measure_files(list(paths), keep_markdown=True)
    for item in counts:
        _emit(
            on_progress,
            type="log",
            stage="ingest",
            level="debug",
            message=f"{item.filename}: {item.detail}",
        )

    added_document_ids: list[int] = []
    conn = connect()
    try:
        ensure_document_page_count(conn)
        ensure_chunks_vector_full(conn)
        owner = corpus_session_id(conn, corpus_id)
        if not owner or owner != session_id:
            raise IngestError("this collection does not belong to the current session")
        encoder_file = encoder_path(encoder_dir(), str(corpus_id))
        if not encoder_file.is_file():
            raise FitError(
                f"collection {corpus_id} has no saved encoder; train it before adding documents"
            )
        existing_pages = corpus_stored_page_count(conn, corpus_id)
        existing_docs = corpus_document_count(conn, corpus_id)
        try:
            total_pages = enforce_combined_page_limit(existing_pages, new_pages)
            check_page_usage(new_pages)
        except PageLimitError as exc:
            _emit(
                on_progress,
                type="log",
                stage="ingest",
                level="error",
                message=str(exc),
            )
            raise
        _emit(
            on_progress,
            type="progress",
            stage="ingest",
            level="info",
            percent=10,
            message=(
                f"Page check passed: {existing_pages} already trained + "
                f"{new_pages} new = {total_pages} of {PAGE_LIMIT} pages."
            ),
        )

        prepared, duplicates = _prepare_documents(
            paths, counts, resolved_types, resolved_sizes, on_progress, stored=(conn, corpus_id)
        )
        total_pages -= sum(
            int(counts[i].pages or 0) for i, doc in enumerate(prepared) if doc.plan.fully_duplicate
        )

        embed_info = active_embedding_info(qwen_is_reachable=qwen_reachable)
        stub_used = bool(embed_info["stub"])
        embed_dim = int(embed_info["dim"])
        embed_provider = str(embed_info["provider"])
        embed_model = str(embed_info["model"])
        _emit_embed_provider_status(
            on_progress, embed_info, subject="New chunk embeddings"
        )

        new_chunks = 0
        per_file_estimates = [
            _estimate_file_chunks(path, counts[i], resolved_types[i], resolved_sizes[i])
            for i, path in enumerate(paths)
        ]
        tracker = _EmbeddingProgressTracker(per_file_estimates, on_progress)
        tracker.emit_start(paths[0].name)

        def _on_ingest_log(message: str) -> None:
            _emit(
                on_progress,
                type="log",
                stage="ingest",
                level="info",
                message=message,
            )

        last_filename: str | None = None
        for index, path in enumerate(paths):
            check_cancelled()
            doc_type = resolved_types[index]
            document = prepared[index]
            if _skip_duplicate_document(document, index, tracker, on_progress):
                continue
            _emit(
                on_progress,
                type="progress",
                stage="ingest",
                level="info",
                percent=10,
                message=(
                    f"Converting and streaming new document {path.name} "
                    f"({index + 1}/{len(paths)}) for collection {corpus_id}."
                ),
            )
            filename, cleaned, convert_ms = document.filename, document.markdown, document.convert_ms
            target_tokens = document.max_tokens
            tracker.refine_file_estimate(index, len(cleaned), doc_type, target_tokens)
            _emit(
                on_progress,
                type="log",
                stage="ingest",
                level="debug",
                message=(
                    f"Converted {filename} to {len(cleaned)} characters of Markdown "
                    f"in {convert_ms} ms."
                ),
            )
            type_label = document_type_label(doc_type)
            embed_started = time.perf_counter()
            conn = ensure_connection(conn)
            result = ingest_markdown(
                cleaned,
                filename,
                max_tokens=target_tokens,
                document_type=doc_type,
                connection=conn,
                corpus_id=corpus_id,
                session_id=session_id,
                embed_fn=tracker.make_embed_fn(filename),
                page_count=counts[index].pages,
                on_log=_on_ingest_log,
                **_dedupe_ingest_kwargs(document, doc_type),
            )
            embed_ms = int((time.perf_counter() - embed_started) * 1000)
            if result.corpus_id != corpus_id:
                raise IngestError("incremental ingest started a new corpus")
            added_document_ids.append(result.document_id)
            new_chunks += result.chunk_count
            last_filename = filename
            tracker.record_file_done(index, result.chunk_count)
            _emit(
                on_progress,
                type="log",
                stage="embed",
                level="info",
                message=(
                    f"{filename}: kept collection {corpus_id}, added {result.chunk_count} "
                    f"chunks ({type_label}, {target_tokens} tokens, 25% overlap) "
                    f"in {embed_ms} ms."
                ),
            )
            document.markdown = ""
            del cleaned
        tracker.finish(new_chunks, last_filename)
        check_cancelled()
        if new_chunks == 0:
            raise IngestError("new documents produced no chunks to train on")

        _emit(
            on_progress,
            type="progress",
            stage="train",
            level="info",
            percent=55,
            message=(
                f"Refitting the PCA-{MANIFOLD_DIM} projection for collection {corpus_id} "
                f"with {new_chunks} new chunks."
            ),
        )

        def on_fit(event: dict) -> None:
            _emit_fit_event(on_progress, event)

        fit_started = time.perf_counter()
        conn = ensure_connection(conn)
        fit_result = fine_tune_corpus(
            corpus_id,
            connection=conn,
            on_progress=on_fit,
        )
        fit_ms = int((time.perf_counter() - fit_started) * 1000)
        elapsed_ms = int((time.perf_counter() - started) * 1000)
        fit_stats = stats_of(fit_result)
        document_count = existing_docs + len(paths) - duplicates.skipped_documents
        changed = (
            "PCA projection updated; every chunk was re-projected to 256-d."
            if fit_result.encoder_changed
            else "PCA projection unchanged; new chunks were projected to 256-d."
        )
        _emit(
            on_progress,
            type="progress",
            stage="project",
            level="info",
            percent=100,
            message=(
                f"Collection {corpus_id} is ready after incremental training. "
                f"Reconstruction loss {fit_result.reconstruction_loss:.6f}. "
                f"{changed} Refit and project took {fit_ms} ms."
                f"{ready_suffix(fit_stats)}"
            ),
        )
        return BuildResult(
            corpus_id=corpus_id,
            document_count=document_count,
            chunk_count=fit_result.chunk_count,
            page_count=total_pages,
            reconstruction_loss=fit_result.reconstruction_loss,
            stub_embeddings=stub_used,
            elapsed_ms=elapsed_ms,
            embedding_provider=embed_provider,
            embedding_model=embed_model,
            embedding_dim=embed_dim,
            stats=fit_stats,
            duplicates=duplicates.to_dict(),
        )
    except JobCancelled:
        if added_document_ids:
            conn = _discard_cancelled_work(
                conn,
                lambda active: delete_documents(active, corpus_id, added_document_ids),
            )
        raise
    finally:
        conn.close()


def ask_collection(
    question: str,
    corpus_id: int | None = None,
    *,
    session_id: str = "",
    corpus_source: str = CORPUS_SOURCE_USER,
    on_progress: ProgressFn | None = None,
    claude_model: str | None = None,
) -> dict:
    """Retrieve passages and rewrite the answer with Claude or local Qwen chat.

    Claude answers when ``CLAUDE_API_KEY`` is set; otherwise local Qwen chat
    is used. Claude always runs on ``CLAUDE_MODEL``; any other ``claude_model``
    is rejected.

    Supports querying either the caller's own session corpus (``corpus_source="user"``)
    or the read-only Encyclopedia Britannica (1911) preset (``corpus_source="britannica"``,
    ``corpus_id=1``). Arbitrary unauthorized corpus IDs are rejected.
    """
    started = time.perf_counter()
    normalized_source = (corpus_source or CORPUS_SOURCE_USER).strip().lower()
    if normalized_source not in VALID_CORPUS_SOURCES:
        raise RetrieveError(
            f"Unsupported corpus_source '{corpus_source}'. "
            f"Expected '{CORPUS_SOURCE_USER}' or '{CORPUS_SOURCE_BRITANNICA}'."
        )

    if normalized_source == CORPUS_SOURCE_BRITANNICA:
        if corpus_id is not None and corpus_id != BRITANNICA_CORPUS_ID:
            raise UnauthorizedCorpusError(
                f"Britannica source only allows querying corpus {BRITANNICA_CORPUS_ID}."
            )
        resolved_corpus_id = BRITANNICA_CORPUS_ID
        corpus_label = BRITANNICA_CORPUS_LABEL
    else:
        if (
            corpus_id is None
            or not isinstance(corpus_id, int)
            or isinstance(corpus_id, bool)
            or corpus_id < 1
        ):
            raise RetrieveError("Train a collection before asking a question.")
        if is_protected_corpus_id(corpus_id):
            raise UnauthorizedCorpusError(
                f"Corpus {corpus_id} is reserved for {BRITANNICA_CORPUS_LABEL}. "
                "Select Britannica to query it."
            )
        if not session_id:
            raise UnauthorizedCorpusError(
                "this collection does not belong to the current session"
            )
        conn = connect()
        try:
            from corpusfit.ingest import corpus_session_id

            try:
                owner = corpus_session_id(conn, corpus_id)
            except IngestError as exc:
                raise UnauthorizedCorpusError(
                    "this collection does not belong to the current session"
                ) from exc
            if not owner or owner != session_id:
                raise UnauthorizedCorpusError(
                    "this collection does not belong to the current session"
                )
            touch_corpus_last_access(conn, corpus_id, session_id=session_id)
        finally:
            conn.close()
        resolved_corpus_id = corpus_id
        corpus_label = f"Collection {resolved_corpus_id}"

    if claude_model:
        validate_claude_model(claude_model)
    use_claude = claude_configured()

    embed_info = active_embedding_info(qwen_is_reachable=qwen_reachable)
    stub_used = bool(embed_info["stub"])
    embed_provider = str(embed_info["provider"])
    embed_model = str(embed_info["model"])
    _emit(
        on_progress,
        type="log",
        stage="retrieve",
        level="info",
        message=(
            f"Retrieving against {BRITANNICA_CORPUS_LABEL} (corpus #{resolved_corpus_id})."
            if normalized_source == CORPUS_SOURCE_BRITANNICA
            else f"Retrieving against collection {resolved_corpus_id}."
        ),
    )
    if embed_provider == "voyage":
        _emit_embed_provider_status(
            on_progress, embed_info, subject="Question embedding"
        )
    elif stub_used:
        _emit(
            on_progress,
            type="log",
            stage="embed",
            level="warn",
            message=(
                "Local Qwen is not reachable. Question embedding will use "
                "deterministic stub vectors."
            ),
        )

    def embed_fn(texts: Sequence[str]) -> list[list[float]]:
        vectors, _stub = pipeline_embed_texts(texts, input_type="query")
        return vectors

    retrieve_started = time.perf_counter()
    result = retrieve(question, resolved_corpus_id, embed_fn=embed_fn)
    retrieval_ms = _stats_elapsed_ms(retrieve_started)
    payload = result_to_dict(result)
    payload["corpus_source"] = normalized_source
    payload["corpus_label"] = corpus_label
    payload["stub_embeddings"] = stub_used
    payload["embedding_provider"] = embed_provider
    payload["embedding_model"] = embed_model
    hits = payload.get("hits") or []
    answer_started = time.perf_counter()
    if use_claude:
        rewrite = rewrite_with_claude(question, hits)
    else:
        rewrite = rewrite_from_passages(question, hits)
    answer_ms = _stats_elapsed_ms(answer_started)
    stats = dict(payload.get("stats") or {})
    stage_timings = dict(stats.get("timings_ms") or {})
    stage_timings.pop("total", None)
    stats["timings_ms"] = {
        **stage_timings,
        "retrieval": retrieval_ms,
        "answer": answer_ms,
    }
    payload.update(rewrite)
    payload["stats"] = refresh_retrieval_summary(stats)
    payload["rewrite_provider"] = "claude" if use_claude else "qwen"
    elapsed_ms = int((time.perf_counter() - started) * 1000)
    payload["elapsed_ms"] = elapsed_ms
    if payload.get("fallback_reason"):
        _emit(
            on_progress,
            type="log",
            stage="retrieve",
            level="warn",
            message=str(payload["fallback_reason"]),
        )
    if payload.get("manifold_threshold") is None:
        label = "PCA-256 candidates" if payload["retrieval_path"] == PCA_RETRIEVAL_PATH else "full vectors searched"
        stage_detail = f"{label}={payload['candidate_count']}"
    else:
        stage_detail = (
            f"32-d candidates={payload['coarse_candidate_count']} "
            f"(>= {payload['coarse_threshold']:.2f}) -> "
            f"256-d candidates={payload['candidate_count']} "
            f"(>= {payload['manifold_threshold']:.2f})"
            if payload.get("coarse_candidate_count") is not None
            else (
                f"256-d candidates={payload['candidate_count']} "
                f"(>= {payload['manifold_threshold']:.2f})"
            )
        )
    _emit(
        on_progress,
        type="log",
        stage="retrieve",
        level="debug",
        message=(
            f"path={payload['retrieval_path']} "
            f"Question chunks={payload['question_chunk_count']} "
            f"corpus chunks={payload['corpus_chunk_count']} "
            f"{stage_detail} "
            f"kept={payload['keep_count']} in {elapsed_ms} ms."
        ),
    )
    if rewrite["rewrite_used"]:
        _emit(
            on_progress,
            type="log",
            stage="rewrite",
            level="info",
            message=(
                f"Answer written with Claude model {rewrite['rewrite_model']}."
                if use_claude
                else f"Answer rewritten with local chat model {rewrite['rewrite_model']}."
            ),
        )
    elif rewrite["rewrite_fallback"]:
        _emit(
            on_progress,
            type="log",
            stage="rewrite",
            level="warn",
            message=(
                f"{'Claude answer' if use_claude else 'Local Qwen rewrite'} was unavailable "
                f"({rewrite['rewrite_fallback']}). Showing retrieved passages."
            ),
        )
    return payload


def page_counts_payload(paths: Sequence[Path]) -> dict:
    counts, total = measure_files(list(paths))
    return {
        "limit": PAGE_LIMIT,
        "total_pages": total,
        "over_limit": total > PAGE_LIMIT,
        "files": [
            {
                "filename": item.filename,
                "pages": item.pages,
                "method": item.method,
                "characters": item.characters,
                "detail": item.detail,
            }
            for item in counts
        ],
    }


def describe_page_counts(counts: Sequence[PageCount]) -> str:
    return ", ".join(f"{item.filename}={item.pages}" for item in counts)
