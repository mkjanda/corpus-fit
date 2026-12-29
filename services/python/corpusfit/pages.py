"""Count or estimate document pages for the 2500-page upload limit.

PDF page counts come from the PDF page tree via pdfplumber. Word, Markdown,
plain-text, and .tab files do not carry a reliable printed page count, so those
types use a documented estimate: 3,000 characters of extracted text per page,
with a minimum of one page for a non-empty file.
"""

from __future__ import annotations

import codecs
from dataclasses import dataclass, field
from pathlib import Path

from corpusfit.convert import ConversionError, convert_file

PAGE_LIMIT = 2500
CHARS_PER_PAGE = 3000
SUPPORTED_SUFFIXES = {".pdf", ".docx", ".txt", ".text", ".md", ".tab"}
_TEXT_SUFFIXES = {".md", ".markdown", ".txt", ".text", ".tab"}
_MEASURE_CHUNK_BYTES = 1024 * 1024


class PageLimitError(ValueError):
    """Raised when a file cannot be measured or the collection exceeds 2500 pages."""


@dataclass(frozen=True)
class PageCount:
    filename: str
    pages: int
    method: str
    characters: int
    detail: str
    markdown: str | None = field(default=None, repr=False, compare=False)


def estimate_pages_from_text(text: str) -> int:
    """Return at least one page for non-empty text, else zero."""
    stripped = text.strip()
    if not stripped:
        return 0
    return max(1, (len(stripped) + CHARS_PER_PAGE - 1) // CHARS_PER_PAGE)


def _estimate_pages_from_char_count(stripped_length: int) -> int:
    if stripped_length <= 0:
        return 0
    return max(1, (stripped_length + CHARS_PER_PAGE - 1) // CHARS_PER_PAGE)


def _count_text_file_characters(source: Path) -> tuple[int, int]:
    """Stream-count normalized total and stripped characters in a text-like file.

    Avoids loading huge files into RAM or running full Markdown conversion twice
    just to estimate pages.
    """
    with source.open("rb") as handle:
        head = handle.read(4)
    if head.startswith((b"\xff\xfe", b"\xfe\xff")):
        encodings: tuple[str, ...] = ("utf-16", "utf-8", "cp1252", "latin-1")
    elif head.startswith(b"\xef\xbb\xbf"):
        encodings = ("utf-8-sig", "utf-8", "cp1252", "latin-1")
    else:
        encodings = ("utf-8", "cp1252", "latin-1")

    for encoding in encodings:
        try:
            return _stream_count_with_encoding(source, encoding)
        except UnicodeDecodeError:
            continue
    return _stream_count_with_encoding(source, "utf-8", errors="replace")


def _stream_count_with_encoding(
    source: Path,
    encoding: str,
    *,
    errors: str = "strict",
) -> tuple[int, int]:
    decoder = codecs.getincrementaldecoder(encoding)(errors=errors)
    total_chars = 0
    first_non_ws: int | None = None
    last_non_ws = -1
    pending_cr = False

    def _consume(text: str) -> None:
        nonlocal total_chars, first_non_ws, last_non_ws, pending_cr
        if not text:
            return
        if pending_cr:
            if text.startswith("\n"):
                text = text[1:]
            pending_cr = False
        if text.endswith("\r"):
            pending_cr = True
            text = text[:-1] + "\n"
        normalized = text.replace("\r\n", "\n").replace("\r", "\n")
        if not normalized:
            return
        chunk_len = len(normalized)
        stripped_left = normalized.lstrip()
        if stripped_left:
            if first_non_ws is None:
                first_non_ws = total_chars + (chunk_len - len(stripped_left))
            stripped_right = normalized.rstrip()
            last_non_ws = total_chars + len(stripped_right) - 1
        total_chars += chunk_len

    with source.open("rb") as handle:
        while True:
            raw = handle.read(_MEASURE_CHUNK_BYTES)
            if not raw:
                break
            _consume(decoder.decode(raw, final=False))
        _consume(decoder.decode(b"", final=True))

    if first_non_ws is None or last_non_ws < first_non_ws:
        return total_chars, 0
    return total_chars, last_non_ws - first_non_ws + 1


def count_pdf_pages(path: Path) -> int:
    try:
        import pdfplumber
    except ImportError as exc:
        raise PageLimitError("pdfplumber is required to count PDF pages") from exc
    try:
        with pdfplumber.open(str(path)) as pdf:
            return len(pdf.pages)
    except Exception as exc:
        raise PageLimitError(f"could not read PDF pages from {path.name}: {exc}") from exc


def measure_file(path: str | Path, *, keep_markdown: bool = False) -> PageCount:
    """Measure one uploaded document without duplicating full-document conversion."""
    source = Path(path)
    if not source.is_file():
        raise PageLimitError(f"file not found: {source}")
    suffix = source.suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise PageLimitError(
            f"unsupported file type {suffix or '(none)'}; "
            "upload PDF, Word (.docx), Markdown, plain text, or .tab"
        )
    if suffix == ".pdf":
        pages = count_pdf_pages(source)
        return PageCount(
            filename=source.name,
            pages=pages,
            method="pdf-pages",
            characters=0,
            detail=f"{pages} PDF page{'s' if pages != 1 else ''} counted from the file.",
        )

    if suffix in _TEXT_SUFFIXES:
        try:
            total_chars, stripped_chars = _count_text_file_characters(source)
        except Exception as exc:
            raise PageLimitError(f"could not read {source.name}: {exc}") from exc
        pages = _estimate_pages_from_char_count(stripped_chars)
        return PageCount(
            filename=source.name,
            pages=pages,
            method="character-estimate",
            characters=total_chars,
            detail=(
                f"Estimated {pages} page{'s' if pages != 1 else ''} from "
                f"{total_chars} characters at {CHARS_PER_PAGE} characters per page."
            ),
        )

    try:
        markdown = convert_file(source)
    except (ConversionError, Exception) as exc:
        raise PageLimitError(f"could not read {source.name}: {exc}") from exc

    pages = estimate_pages_from_text(markdown)
    return PageCount(
        filename=source.name,
        pages=pages,
        method="character-estimate",
        characters=len(markdown),
        detail=(
            f"Estimated {pages} page{'s' if pages != 1 else ''} from "
            f"{len(markdown)} characters at {CHARS_PER_PAGE} characters per page."
        ),
        markdown=markdown if keep_markdown else None,
    )


def measure_files(
    paths: list[Path],
    *,
    keep_markdown: bool = False,
) -> tuple[list[PageCount], int]:
    counts = [measure_file(path, keep_markdown=keep_markdown) for path in paths]
    total = sum(item.pages for item in counts)
    return counts, total


def enforce_page_limit(total_pages: int, limit: int = PAGE_LIMIT) -> None:
    if total_pages > limit:
        raise PageLimitError(
            f"collection is {total_pages} pages; the upload limit is {limit} pages"
        )


def enforce_combined_page_limit(
    existing_pages: int,
    new_pages: int,
    limit: int = PAGE_LIMIT,
) -> int:
    """Reject an incremental upload when trained pages plus new pages exceed the cap.

    The 2500-page limit covers the whole collection, not only the files added
    after the first train.
    """
    total = int(existing_pages) + int(new_pages)
    if total > limit:
        raise PageLimitError(
            f"collection would be {total} pages including {existing_pages} already "
            f"trained; the upload limit is {limit} pages"
        )
    return total
