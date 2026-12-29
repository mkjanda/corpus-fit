"""Split cleaned Markdown into overlapping token chunks with character offsets."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterator
import math
import re
from dataclasses import dataclass

DEFAULT_DOCUMENT_TYPE = "narrative"
DEFAULT_MAX_TOKENS = 128
# Chunk sizes offered for new uploads. Stored chunks of any other size, such
# as the retired 256-token preset, are read as they are.
CHUNK_SIZES: tuple[int, ...] = (128, 512)
DEFAULT_OVERLAP_RATIO = 0.25
DEFAULT_CHARS_PER_TOKEN = 4.0

DOCUMENT_TYPE_TOKENS: dict[str, int] = {
    "narrative": DEFAULT_MAX_TOKENS,
    "web_page": DEFAULT_MAX_TOKENS,
    "analytical": DEFAULT_MAX_TOKENS,
}

DOCUMENT_TYPE_LABELS: dict[str, str] = {
    "narrative": "Narrative",
    "web_page": "Web Page",
    "analytical": "Analytical",
}

_DOCUMENT_TYPE_ALIASES: dict[str, str] = {
    "narrative": "narrative",
    "fiction": "narrative",
    "web_page": "web_page",
    "webpage": "web_page",
    "web-page": "web_page",
    "web page": "web_page",
    "analytical": "analytical",
    "nonfiction": "analytical",
    "non-fiction": "analytical",
    "non_fiction": "analytical",
    "non fiction": "analytical",
}

_MIN_BREAK_RATIO = 0.6

# Offline deterministic pre-tokenizer modeled on GPT/Qwen token boundaries:
# English contractions, single CJK/Kana/Hangul characters, 1-3 digit runs,
# alphabetic word runs, and individual non-whitespace punctuation/symbols.
_TOKEN_RE = re.compile(
    r"(?:'(?:[sSdDmMtT]|[rR][eE]|[vV][eE]|[lL][lL])"
    r"|[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uac00-\ud7af]"
    r"|\d{1,3}"
    r"|[^\W\d_\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uac00-\ud7af]+"
    r"|[^\s])"
)


@dataclass(frozen=True)
class MarkdownChunk:
    """A slice of cleaned Markdown with exact character bounds and index."""

    body: str
    start_char: int
    end_char: int
    index: int
    token_count: int = 0

    @property
    def offset(self) -> int:
        """Start character offset in the cleaned Markdown (alias for ``start_char``)."""
        return self.start_char

    @property
    def metadata(self) -> dict[str, int]:
        return {
            "index": self.index,
            "offset": self.start_char,
            "start_char": self.start_char,
            "end_char": self.end_char,
            "token_count": self.token_count,
        }


def normalize_document_type(document_type: str | None) -> str:
    """Normalize a document type to ``'narrative'``, ``'web_page'``, or ``'analytical'``.

    ``None``, empty strings, and ``'unspecified'`` default to ``'narrative'``.
    Legacy aliases (``'fiction'``, ``'nonfiction'``) and ``'webpage'``/``'web-page'``
    variants map to their canonical ids.
    """
    if document_type is None:
        return DEFAULT_DOCUMENT_TYPE
    if not isinstance(document_type, str):
        raise ValueError("document_type must be a string or None")
    cleaned = document_type.strip().lower()
    if not cleaned or cleaned == "unspecified":
        return DEFAULT_DOCUMENT_TYPE
    resolved = _DOCUMENT_TYPE_ALIASES.get(cleaned)
    if resolved is not None:
        return resolved
    raise ValueError(
        f"unsupported document_type {document_type!r}; "
        "expected 'narrative', 'web_page', or 'analytical'"
    )


def document_type_label(document_type: str | None = None) -> str:
    """Return the human-readable preset label for ``document_type``."""
    return DOCUMENT_TYPE_LABELS[normalize_document_type(document_type)]


def max_tokens_for_document_type(document_type: str | None = None) -> int:
    """Return the default token window size for ``document_type``."""
    normalized = normalize_document_type(document_type)
    return DOCUMENT_TYPE_TOKENS[normalized]


def normalize_chunk_size(value: object) -> int:
    """Return ``value`` as one of ``CHUNK_SIZES``, else raise ``ValueError``."""
    size: int | None = None
    if isinstance(value, int) and not isinstance(value, bool):
        size = value
    elif isinstance(value, str) and value.strip().isascii() and value.strip().isdigit():
        size = int(value.strip())
    if size not in CHUNK_SIZES:
        allowed = " or ".join(str(item) for item in CHUNK_SIZES)
        raise ValueError(f"chunk size must be {allowed} tokens")
    return size


def parse_chunk_sizes_values(
    raw_values: list[str],
    document_types: list[str],
) -> list[int]:
    """Parse per-file chunk sizes from repeated form values or a JSON array."""
    import json

    items: list[object]
    if len(raw_values) == 1 and raw_values[0].lstrip().startswith("["):
        try:
            decoded = json.loads(raw_values[0])
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid chunk_sizes JSON: {exc}") from exc
        if not isinstance(decoded, list):
            raise ValueError("chunk_sizes JSON must be an array")
        items = decoded
    else:
        items = list(raw_values)

    if len(items) != len(document_types):
        raise ValueError(
            f"chunk_sizes count ({len(items)}) must match uploaded file count ({len(document_types)})"
        )
    return [
        max_tokens_for_document_type(doc_type) if item is None else normalize_chunk_size(item)
        for item, doc_type in zip(items, document_types)
    ]


def parse_document_types_values(
    raw_values: list[str] | None,
    file_count: int,
) -> list[str]:
    """Parse per-file document types from repeated form values or a JSON array."""
    if file_count < 0:
        raise ValueError("file_count must be non-negative")
    if not raw_values:
        return [DEFAULT_DOCUMENT_TYPE] * file_count

    import json

    items: list[object]
    if len(raw_values) == 1 and raw_values[0].lstrip().startswith("["):
        try:
            decoded = json.loads(raw_values[0])
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid document_types JSON: {exc}") from exc
        if not isinstance(decoded, list):
            raise ValueError("document_types JSON must be an array")
        items = decoded
    else:
        items = list(raw_values)

    if len(items) != file_count:
        raise ValueError(
            f"document_types count ({len(items)}) must match uploaded file count ({file_count})"
        )

    resolved: list[str] = []
    for item in items:
        if item is None:
            resolved.append(DEFAULT_DOCUMENT_TYPE)
            continue
        if not isinstance(item, str):
            raise ValueError(
                "each document_types entry must be 'narrative', 'web_page', or 'analytical'"
            )
        resolved.append(normalize_document_type(item))
    return resolved


def tokenize_spans(text: str) -> list[tuple[int, int]]:
    """Return ``(start_char, end_char)`` spans for every offline token in ``text``."""
    if not text:
        return []
    return [(match.start(), match.end()) for match in _TOKEN_RE.finditer(text)]


def count_tokens(text: str) -> int:
    """Count offline tokens in ``text``."""
    return len(tokenize_spans(text))


def _resolve_window(
    max_tokens: int | None,
    overlap_tokens: int | None,
    overlap_ratio: float,
    document_type: str | None,
) -> tuple[int, int]:
    normalized_type = normalize_document_type(document_type)
    if max_tokens is None:
        resolved_max = DOCUMENT_TYPE_TOKENS[normalized_type]
    else:
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1:
            raise ValueError("max_tokens must be an integer of at least 1")
        resolved_max = max_tokens

    if overlap_tokens is not None:
        if isinstance(overlap_tokens, bool) or not isinstance(overlap_tokens, int):
            raise ValueError("overlap_tokens must be an integer")
        if overlap_tokens < 0 or overlap_tokens >= resolved_max:
            raise ValueError(
                f"overlap_tokens must be between 0 and {resolved_max - 1}; got {overlap_tokens}"
            )
        return resolved_max, overlap_tokens

    if (
        isinstance(overlap_ratio, bool)
        or not isinstance(overlap_ratio, (int, float))
        or not math.isfinite(overlap_ratio)
        or overlap_ratio < 0.0
        or overlap_ratio >= 1.0
    ):
        raise ValueError("overlap_ratio must be a finite number in [0, 1)")

    resolved_overlap = min(resolved_max - 1, max(0, int(resolved_max * overlap_ratio)))
    return resolved_max, resolved_overlap


def estimate_chunk_count(
    char_count: int,
    max_tokens: int | None = None,
    *,
    overlap_tokens: int | None = None,
    overlap_ratio: float = DEFAULT_OVERLAP_RATIO,
    document_type: str | None = None,
    chars_per_token: float = DEFAULT_CHARS_PER_TOKEN,
) -> int:
    """Estimate the number of chunks from a character/byte count without tokenizing."""
    resolved_max, resolved_overlap = _resolve_window(
        max_tokens=max_tokens,
        overlap_tokens=overlap_tokens,
        overlap_ratio=overlap_ratio,
        document_type=document_type,
    )
    if char_count <= 0:
        return 0
    rate = chars_per_token if chars_per_token > 0 else DEFAULT_CHARS_PER_TOKEN
    estimated_tokens = max(1, math.ceil(char_count / rate))
    if estimated_tokens <= resolved_max:
        return 1
    stride = max(1, resolved_max - resolved_overlap)
    return 1 + math.ceil((estimated_tokens - resolved_max) / stride)


def iter_chunks(
    markdown: str,
    max_tokens: int | None = None,
    *,
    overlap_tokens: int | None = None,
    overlap_ratio: float = DEFAULT_OVERLAP_RATIO,
    document_type: str | None = None,
) -> Iterator[MarkdownChunk]:
    """Lazily yield overlapping token-bounded chunks with O(max_tokens) memory.

    Produces chunks byte-for-byte identical to ``chunk_markdown`` while keeping
    at most ``max_tokens + 1`` token spans in a bounded sliding window instead
    of materializing all spans across the entire document.
    """
    resolved_max, resolved_overlap = _resolve_window(
        max_tokens=max_tokens,
        overlap_tokens=overlap_tokens,
        overlap_ratio=overlap_ratio,
        document_type=document_type,
    )
    return _iter_chunks_windowed(markdown, resolved_max, resolved_overlap)


def _iter_chunks_windowed(
    markdown: str,
    resolved_max: int,
    resolved_overlap: int,
) -> Iterator[MarkdownChunk]:
    if not markdown:
        return

    min_break = min(
        resolved_max,
        max(resolved_overlap + 1, int(resolved_max * _MIN_BREAK_RATIO)),
    )

    token_iter = _TOKEN_RE.finditer(markdown)
    window: deque[tuple[int, int]] = deque()
    chunk_index = 0
    is_first = True

    while True:
        while len(window) <= resolved_max:
            match = next(token_iter, None)
            if match is None:
                break
            window.append((match.start(), match.end()))

        if not window:
            break

        start_char = 0 if is_first else window[0][0]
        is_first = False

        if len(window) <= resolved_max:
            end_char = len(markdown)
            yield MarkdownChunk(
                body=markdown[start_char:end_char],
                start_char=start_char,
                end_char=end_char,
                index=chunk_index,
                token_count=len(window),
            )
            break

        end_rel = _best_window_break(markdown, window, resolved_max, min_break)
        end_char = window[end_rel - 1][1]
        yield MarkdownChunk(
            body=markdown[start_char:end_char],
            start_char=start_char,
            end_char=end_char,
            index=chunk_index,
            token_count=end_rel,
        )
        chunk_index += 1

        advance = max(1, end_rel - resolved_overlap)
        for _ in range(advance):
            window.popleft()


def chunk_markdown(
    markdown: str,
    max_tokens: int | None = None,
    *,
    overlap_tokens: int | None = None,
    overlap_ratio: float = DEFAULT_OVERLAP_RATIO,
    document_type: str | None = None,
) -> list[MarkdownChunk]:
    """Split cleaned Markdown into token-bounded chunks with 25% default overlap.

    When ``max_tokens`` is omitted, every ``document_type`` (``"narrative"``,
    ``"web_page"``, ``"analytical"``) uses 128 tokens (32-token overlap at 25%).

    Each ``MarkdownChunk`` records its 0-based ``index``, exact ``start_char``
    and ``end_char`` offsets in ``markdown``, ``body == markdown[start_char:end_char]``,
    and ``token_count``. Breaks prefer paragraph boundaries (``\\n\\n``), then
    line breaks (``\\n``), then exact token boundaries, while guaranteeing strict
    forward progress on every step. Empty or whitespace-only input yields ``[]``.
    """
    return list(
        iter_chunks(
            markdown,
            max_tokens=max_tokens,
            overlap_tokens=overlap_tokens,
            overlap_ratio=overlap_ratio,
            document_type=document_type,
        )
    )


def _best_window_break(
    markdown: str,
    window: deque[tuple[int, int]],
    max_tokens: int,
    min_break: int,
) -> int:
    for separator in ("\n\n", "\n"):
        for end_rel in range(max_tokens, min_break - 1, -1):
            gap = markdown[window[end_rel - 1][1] : window[end_rel][0]]
            if separator in gap:
                return end_rel
    return max_tokens
