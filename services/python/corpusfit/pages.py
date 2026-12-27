"""Count or estimate document pages for the 50-page upload limit.

PDF page counts come from the PDF page tree via pdfplumber. Word, Markdown,
plain-text, and .tab files do not carry a reliable printed page count, so those
types use a documented estimate: 3,000 characters of extracted text per page,
with a minimum of one page for a non-empty file.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from corpusfit.convert import ConversionError, convert_file
from corpusfit.ingest import load_cleaned_markdown

PAGE_LIMIT = 50
CHARS_PER_PAGE = 3000
SUPPORTED_SUFFIXES = {".pdf", ".docx", ".txt", ".text", ".md", ".tab"}


class PageLimitError(ValueError):
    """Raised when a file cannot be measured or the collection exceeds 50 pages."""


@dataclass(frozen=True)
class PageCount:
    filename: str
    pages: int
    method: str
    characters: int
    detail: str


def estimate_pages_from_text(text: str) -> int:
    """Return at least one page for non-empty text, else zero."""
    stripped = text.strip()
    if not stripped:
        return 0
    return max(1, (len(stripped) + CHARS_PER_PAGE - 1) // CHARS_PER_PAGE)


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


def measure_file(path: str | Path) -> PageCount:
    """Measure one uploaded document."""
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
        try:
            _filename, markdown = load_cleaned_markdown(source)
            characters = len(markdown)
        except Exception:
            characters = 0
        return PageCount(
            filename=source.name,
            pages=pages,
            method="pdf-pages",
            characters=characters,
            detail=f"{pages} PDF page{'s' if pages != 1 else ''} counted from the file.",
        )

    try:
        if suffix in {".md", ".markdown", ".txt", ".text", ".tab"}:
            _filename, markdown = load_cleaned_markdown(source)
        else:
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
    )


def measure_files(paths: list[Path]) -> tuple[list[PageCount], int]:
    counts = [measure_file(path) for path in paths]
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

    The 50-page limit covers the whole collection, not only the files added
    after the first train.
    """
    total = int(existing_pages) + int(new_pages)
    if total > limit:
        raise PageLimitError(
            f"collection would be {total} pages including {existing_pages} already "
            f"trained; the upload limit is {limit} pages"
        )
    return total
