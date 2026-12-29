"""Preview how many chunks uploaded documents will produce when trained."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from corpusfit.chunk import DOCUMENT_TYPE_TOKENS, iter_chunks
from corpusfit.ingest import load_cleaned_markdown
from corpusfit.pages import (
    CHARS_PER_PAGE,
    PAGE_LIMIT,
    PageLimitError,
    measure_file,
)

# Upper bound on characters parsed for previews. PDF pages can hold more than
# the 3,000-character estimate, so allow some headroom above the page limit.
MAX_PREVIEW_CHARACTERS = PAGE_LIMIT * CHARS_PER_PAGE * 4


def chunk_counts_for_markdown(markdown: str) -> dict[str, int]:
    """Chunk counts per document type, using the same chunker as ingest."""
    cleaned = markdown.replace("\r\n", "\n").replace("\r", "\n")
    return {
        doc_type: sum(1 for _ in iter_chunks(cleaned, document_type=doc_type))
        for doc_type in DOCUMENT_TYPE_TOKENS
    }


def preview_chunk_counts(paths: Sequence[Path]) -> list[dict]:
    """Return one preview per file, in upload order.

    A file that is over the page limit or cannot be parsed gets a ``None``
    count so the caller can fall back to an estimate.
    """
    results: list[dict] = []
    pages_used = 0
    chars_used = 0
    for path in paths:
        entry: dict = {"filename": path.name, "characters": None, "chunk_counts": None}
        results.append(entry)
        try:
            measured = measure_file(path, keep_markdown=True)
        except PageLimitError:
            continue
        pages_used += measured.pages
        if pages_used > PAGE_LIMIT or chars_used >= MAX_PREVIEW_CHARACTERS:
            continue
        try:
            markdown = measured.markdown
            if markdown is None:
                _name, markdown = load_cleaned_markdown(path)
        except Exception:  # noqa: BLE001 - previews are best effort
            continue
        entry["characters"] = len(markdown)
        chars_used += len(markdown)
        if chars_used > MAX_PREVIEW_CHARACTERS:
            continue
        entry["chunk_counts"] = chunk_counts_for_markdown(markdown)
    return results
