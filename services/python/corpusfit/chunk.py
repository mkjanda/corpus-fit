"""Split cleaned Markdown into contiguous chunks with start offsets."""

from __future__ import annotations

from dataclasses import dataclass

DEFAULT_MAX_CHARS = 1200
_MIN_BREAK_RATIO = 0.4


@dataclass(frozen=True)
class MarkdownChunk:
    """A contiguous slice of cleaned Markdown."""

    body: str
    offset: int

    @property
    def metadata(self) -> dict[str, int]:
        return {"offset": self.offset}


def chunk_markdown(markdown: str, max_chars: int = DEFAULT_MAX_CHARS) -> list[MarkdownChunk]:
    """Return chunks whose bodies concatenate back to ``markdown``.

    Each chunk records the character offset of its start in the cleaned
    Markdown. Breaks prefer paragraph boundaries, then line breaks, then
    whitespace. An empty document yields no chunks.
    """
    if max_chars < 1:
        raise ValueError("max_chars must be at least 1")
    if not markdown:
        return []

    chunks: list[MarkdownChunk] = []
    start = 0
    length = len(markdown)
    min_break = max(1, int(max_chars * _MIN_BREAK_RATIO))

    while start < length:
        remaining = length - start
        if remaining <= max_chars:
            chunks.append(MarkdownChunk(body=markdown[start:], offset=start))
            break
        window = markdown[start : start + max_chars]
        split_at = _best_break(window, min_break)
        end = start + split_at
        chunks.append(MarkdownChunk(body=markdown[start:end], offset=start))
        start = end
    return chunks


def _best_break(window: str, min_break: int) -> int:
    for separator in ("\n\n", "\n", " "):
        index = window.rfind(separator)
        if index >= min_break:
            return index + len(separator)
    return len(window)
