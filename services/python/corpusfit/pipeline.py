"""Build one user collection: convert, chunk, embed, train, and project.

The HTTP train endpoint calls this module and streams progress events. Each
collection is stored as its own corpus and never mixed with Britannica or
another session's documents.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

from corpusfit.fit import FitError, fit_corpus
from corpusfit.ingest import (
    IngestError,
    connect,
    ingest_markdown,
    load_cleaned_markdown,
    pipeline_embed_texts,
)
from corpusfit.pages import PageCount, PageLimitError, enforce_page_limit, measure_files
from corpusfit.qwen_embed import qwen_reachable
from corpusfit.retrieve import RetrieveError, retrieve, result_to_dict

ProgressFn = Callable[[dict], None]


@dataclass(frozen=True)
class BuildResult:
    corpus_id: int
    document_count: int
    chunk_count: int
    page_count: int
    reconstruction_loss: float
    stub_embeddings: bool
    elapsed_ms: int


def _emit(on_progress: ProgressFn | None, **event) -> None:
    if on_progress is not None:
        on_progress(event)


def _embed_chunks(texts: Sequence[str]) -> list[list[float]]:
    vectors, _stub = pipeline_embed_texts(texts)
    return vectors


def build_collection(
    paths: Sequence[Path],
    *,
    session_id: str,
    on_progress: ProgressFn | None = None,
) -> BuildResult:
    """Ingest uploaded files into one corpus, then train and project it."""
    started = time.perf_counter()
    if not paths:
        raise IngestError("upload at least one document before training")
    if not session_id:
        raise IngestError("a session id is required to train a user collection")

    _emit(
        on_progress,
        type="progress",
        stage="ingest",
        level="info",
        percent=4,
        message=f"Checking page counts for {len(paths)} file(s).",
    )
    counts, total_pages = measure_files(list(paths))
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
        message=f"Page check passed: {total_pages} of 50 pages.",
    )

    stub_used = not qwen_reachable()
    if stub_used:
        _emit(
            on_progress,
            type="log",
            stage="embed",
            level="warn",
            message=(
                "Local Qwen is not reachable at 127.0.0.1:11434. "
                "Training will use deterministic stub embeddings."
            ),
        )
    else:
        _emit(
            on_progress,
            type="log",
            stage="embed",
            level="info",
            message="Local Qwen is reachable. Chunk embeddings will use the real model.",
        )

    conn = connect()
    corpus_id: int | None = None
    chunk_count = 0
    try:
        for index, path in enumerate(paths, start=1):
            _emit(
                on_progress,
                type="progress",
                stage="ingest",
                level="info",
                percent=10 + int(40 * (index - 1) / max(len(paths), 1)),
                message=f"Converting and ingesting {path.name} ({index}/{len(paths)}).",
            )
            convert_started = time.perf_counter()
            filename, markdown = load_cleaned_markdown(path)
            convert_ms = int((time.perf_counter() - convert_started) * 1000)
            _emit(
                on_progress,
                type="log",
                stage="ingest",
                level="debug",
                message=(
                    f"Converted {filename} to {len(markdown)} characters of Markdown "
                    f"in {convert_ms} ms."
                ),
            )
            embed_started = time.perf_counter()
            result = ingest_markdown(
                markdown,
                filename,
                connection=conn,
                corpus_id=corpus_id,
                session_id=session_id,
                embed_fn=_embed_chunks,
            )
            embed_ms = int((time.perf_counter() - embed_started) * 1000)
            corpus_id = result.corpus_id
            chunk_count += result.chunk_count
            _emit(
                on_progress,
                type="log",
                stage="embed",
                level="info",
                message=(
                    f"{filename}: corpus {corpus_id}, {result.chunk_count} chunks "
                    f"embedded in {embed_ms} ms."
                ),
            )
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
                f"Training the 1500-1024-512-256 autoencoder on {chunk_count} chunks."
            ),
        )

        def on_fit(event: dict) -> None:
            epoch = event.get("epoch")
            epochs = event.get("epochs")
            stage = event.get("stage") or "train"
            percent = 92 if stage == "project" else 55
            if isinstance(epoch, int) and isinstance(epochs, int) and epochs:
                percent = 55 + int(35 * epoch / epochs)
            _emit(
                on_progress,
                type="progress" if epoch else "log",
                stage=stage,
                level="info" if epoch else "debug",
                percent=percent,
                message=str(event.get("message") or "Training…"),
                epoch=epoch,
                epochs=epochs,
                loss=event.get("loss"),
            )

        fit_started = time.perf_counter()
        fit_result = fit_corpus(
            corpus_id,
            connection=conn,
            on_progress=on_fit,
        )
        fit_ms = int((time.perf_counter() - fit_started) * 1000)
        elapsed_ms = int((time.perf_counter() - started) * 1000)
        _emit(
            on_progress,
            type="progress",
            stage="project",
            level="info",
            percent=100,
            message=(
                f"Collection {corpus_id} is ready. Reconstruction loss "
                f"{fit_result.reconstruction_loss:.6f}. Train and project took {fit_ms} ms."
            ),
        )
        return BuildResult(
            corpus_id=corpus_id,
            document_count=len(paths),
            chunk_count=fit_result.chunk_count,
            page_count=total_pages,
            reconstruction_loss=fit_result.reconstruction_loss,
            stub_embeddings=stub_used,
            elapsed_ms=elapsed_ms,
        )
    finally:
        conn.close()


def ask_collection(
    question: str,
    corpus_id: int,
    *,
    session_id: str,
    on_progress: ProgressFn | None = None,
) -> dict:
    """Retrieve passages for a question against one trained user collection."""
    started = time.perf_counter()
    conn = connect()
    try:
        from corpusfit.ingest import corpus_session_id

        owner = corpus_session_id(conn, corpus_id)
        if owner != session_id:
            raise RetrieveError("this collection does not belong to the current session")
    finally:
        conn.close()

    stub_used = not qwen_reachable()
    _emit(
        on_progress,
        type="log",
        stage="retrieve",
        level="info",
        message=f"Retrieving against collection {corpus_id}.",
    )
    if stub_used:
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
        vectors, _stub = pipeline_embed_texts(texts)
        return vectors

    result = retrieve(question, corpus_id, embed_fn=embed_fn)
    elapsed_ms = int((time.perf_counter() - started) * 1000)
    payload = result_to_dict(result)
    payload["stub_embeddings"] = stub_used
    payload["elapsed_ms"] = elapsed_ms
    _emit(
        on_progress,
        type="log",
        stage="retrieve",
        level="debug",
        message=(
            f"Question chunks={payload['question_chunk_count']} "
            f"corpus chunks={payload['corpus_chunk_count']} "
            f"256-d candidates={payload['candidate_count']} "
            f"kept={payload['keep_count']} in {elapsed_ms} ms."
        ),
    )
    return payload


def page_counts_payload(paths: Sequence[Path]) -> dict:
    counts, total = measure_files(list(paths))
    return {
        "limit": 50,
        "total_pages": total,
        "over_limit": total > 50,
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
