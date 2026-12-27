"""Convert Word, PDF, plain-text, and tab-delimited (.tab) documents to Markdown.

Detects headings, subheadings, tables, lists, and similar structure when the
source format exposes it. Extra whitespace is collapsed in the Markdown output.
"""

from __future__ import annotations

import argparse
import re
import statistics
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

SUPPORTED_SUFFIXES = {".docx", ".pdf", ".txt", ".text", ".md", ".tab"}

_ATX_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_SETEXT_H1 = re.compile(r"^=+\s*$")
_SETEXT_H2 = re.compile(r"^-{2,}\s*$")
_MD_TABLE_ROW = re.compile(r"^\s*\|.+\|\s*$")
_MD_TABLE_SEP = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)+\|?\s*$")
_NUMBERED_HEADING = re.compile(
    r"^(\d+(?:\.\d+){0,3})[.)]?\s+([A-Z][^\n]{0,80})$"
)
_CHAPTER_HEADING = re.compile(
    r"^(chapter|section|part|appendix)\s+[\divxlcdm]+[.:]?\s*(.*)$",
    re.IGNORECASE,
)
_BULLET_LINE = re.compile(r"^([-*+]|\d+[.)])\s+\S")
_ALL_CAPS_LINE = re.compile(r"^[A-Z0-9][A-Z0-9 ,:'/&-]{2,72}$")
_WS_RUN = re.compile(r"[^\S\n]+")
_MULTI_BLANK = re.compile(r"\n{3,}")
_HEADING_STYLE = re.compile(r"^(heading|überschrift|titre)\s*(\d+)$", re.IGNORECASE)
_TITLE_STYLES = {"title", "subtitle"}
_BULLET_STYLES = re.compile(r"list\s*bullet|bullet", re.IGNORECASE)
_NUMBER_STYLES = re.compile(r"list\s*number|number", re.IGNORECASE)


class ConversionError(ValueError):
    """Raised when a document cannot be converted."""


@dataclass
class Block:
    kind: str
    text: str = ""
    level: int = 0
    rows: list[list[str]] = field(default_factory=list)
    ordered: bool = False


def convert_file(path: str | Path) -> str:
    """Read a document from disk and return Markdown."""
    source = Path(path)
    if not source.is_file():
        raise ConversionError(f"file not found: {source}")
    suffix = source.suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise ConversionError(
            f"unsupported file type {suffix or '(none)'}; "
            f"expected one of {', '.join(sorted(SUPPORTED_SUFFIXES))}"
        )
    if suffix == ".docx":
        blocks = _docx_blocks(source)
    elif suffix == ".pdf":
        blocks = _pdf_blocks(source)
    elif suffix == ".tab":
        blocks = _tab_blocks(_read_text(source))
    else:
        blocks = _text_blocks(_read_text(source))
    return render_markdown(blocks)


def convert_text(text: str) -> str:
    """Convert a plain-text string to Markdown."""
    return render_markdown(_text_blocks(text))


def convert_tab(text: str) -> str:
    """Convert tab-delimited (.tab) text to normalized Markdown."""
    return render_markdown(_tab_blocks(text))


def render_markdown(blocks: Sequence[Block]) -> str:
    """Turn structured blocks into normalized Markdown."""
    parts: list[str] = []
    prev_kind = ""
    for block in blocks:
        rendered = _render_block(block)
        if not rendered:
            continue
        if parts:
            if block.kind == "list_item" and prev_kind == "list_item":
                parts.append("\n")
            else:
                parts.append("\n\n")
        parts.append(rendered)
        prev_kind = block.kind
    markdown = "".join(parts).strip()
    return _normalize_markdown(markdown)


def _render_block(block: Block) -> str:
    if block.kind == "heading":
        level = min(max(block.level, 1), 6)
        return f"{'#' * level} {_clean_inline(block.text)}"
    if block.kind == "table":
        return _table_to_markdown(block.rows)
    if block.kind == "list_item":
        marker = "1." if block.ordered else "-"
        return f"{marker} {_clean_inline(block.text)}"
    if block.kind == "quote":
        lines = [_clean_inline(line) for line in block.text.splitlines() if line.strip()]
        return "\n".join(f"> {line}" for line in lines)
    return _clean_paragraph(block.text)


def _clean_table_cell(text: str) -> str:
    return re.sub(r"(?<!\\)\|", r"\\|", _clean_inline(text))


def _table_to_markdown(rows: Sequence[Sequence[str]]) -> str:
    cleaned = [[_clean_table_cell(cell) for cell in row] for row in rows if any(c.strip() for c in row)]
    if not cleaned:
        return ""
    width = max(len(row) for row in cleaned)
    padded = [list(row) + [""] * (width - len(row)) for row in cleaned]
    header, body = padded[0], padded[1:]
    if not any(cell.strip() for cell in header):
        header = [f"Column {i}" for i in range(1, width + 1)]
        body = padded
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join("---" for _ in header) + " |",
    ]
    for row in body:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _split_markdown_table_line(line: str) -> list[str]:
    inner = line.strip()
    if inner.startswith("|"):
        inner = inner[1:]
    if inner.endswith("|") and not inner.endswith(r"\|"):
        inner = inner[:-1]
    return [re.sub(r"[ \t]+", " ", cell).strip() for cell in re.split(r"(?<!\\)\|", inner)]


def _normalize_markdown(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = []
    for line in text.split("\n"):
        if line.startswith("|"):
            cells = _split_markdown_table_line(line)
            lines.append("| " + " | ".join(cells) + " |")
        else:
            lines.append(_WS_RUN.sub(" ", line).rstrip())
    collapsed = _MULTI_BLANK.sub("\n\n", "\n".join(lines)).strip()
    return collapsed + ("\n" if collapsed else "")


def _clean_inline(text: str) -> str:
    text = text.replace("\u00a0", " ").replace("\u200b", "")
    text = text.replace("\r\n", " ").replace("\n", " ").replace("\r", " ")
    return _WS_RUN.sub(" ", text).strip()


def _clean_paragraph(text: str) -> str:
    text = text.replace("\u00a0", " ").replace("\u200b", "")
    paragraphs = re.split(r"\n\s*\n", text.replace("\r\n", "\n").replace("\r", "\n"))
    cleaned = []
    for paragraph in paragraphs:
        line = _WS_RUN.sub(" ", paragraph.replace("\n", " ")).strip()
        if line:
            cleaned.append(line)
    return "\n\n".join(cleaned)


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


# --- plain text and tab-delimited text --------------------------------------


def _tab_blocks(text: str) -> list[Block]:
    return _text_blocks(text, tab_mode=True)


def _text_blocks(text: str, *, tab_mode: bool = False) -> list[Block]:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    raw_lines = text.split("\n")
    blocks: list[Block] = []
    i = 0
    paragraph: list[str] = []

    def flush_paragraph() -> None:
        nonlocal paragraph
        if paragraph:
            joined = " ".join(part.strip() for part in paragraph if part.strip())
            if joined:
                blocks.append(Block(kind="paragraph", text=joined))
            paragraph = []

    while i < len(raw_lines):
        line = raw_lines[i]
        stripped = line.strip()
        nxt = raw_lines[i + 1].strip() if i + 1 < len(raw_lines) else ""

        if not stripped:
            flush_paragraph()
            i += 1
            continue

        if tab_mode and _starts_tab_table(raw_lines, i):
            table, consumed = _consume_tab_table(raw_lines, i)
            if table:
                flush_paragraph()
                blocks.append(Block(kind="table", rows=table))
                i += consumed
                continue
            if _has_internal_tab(line):
                flush_paragraph()
                cells = [_clean_inline(cell) for cell in line.split("\t")]
                non_empty = [cell for cell in cells if cell]
                if non_empty:
                    blocks.append(Block(kind="paragraph", text=" | ".join(non_empty)))
                i += 1
                continue

        if _MD_TABLE_ROW.match(stripped) or _looks_like_delimited_row(stripped):
            table, consumed = _consume_text_table(raw_lines, i)
            if table:
                flush_paragraph()
                blocks.append(Block(kind="table", rows=table))
                i += consumed
                continue

        atx = _ATX_HEADING.match(stripped)
        if atx:
            flush_paragraph()
            blocks.append(Block(kind="heading", text=atx.group(2), level=len(atx.group(1))))
            i += 1
            continue

        if nxt and _SETEXT_H1.match(nxt):
            flush_paragraph()
            blocks.append(Block(kind="heading", text=stripped, level=1))
            i += 2
            continue
        if nxt and _SETEXT_H2.match(nxt) and not _MD_TABLE_SEP.match(stripped):
            flush_paragraph()
            blocks.append(Block(kind="heading", text=stripped, level=2))
            i += 2
            continue

        heading_level = _plain_heading_level(stripped, nxt)
        if heading_level:
            flush_paragraph()
            blocks.append(Block(kind="heading", text=stripped, level=heading_level))
            i += 1
            continue

        if _BULLET_LINE.match(stripped):
            flush_paragraph()
            ordered = bool(re.match(r"^\d+[.)]\s+", stripped))
            item = re.sub(r"^([-*+]|\d+[.)])\s+", "", stripped)
            blocks.append(Block(kind="list_item", text=item, ordered=ordered))
            i += 1
            continue

        paragraph.append(stripped)
        i += 1

    flush_paragraph()
    return blocks


def _plain_heading_level(line: str, next_line: str) -> int:
    if len(line) > 90:
        return 0
    if line.endswith((".", ",", ";", ":")) and not _CHAPTER_HEADING.match(line):
        return 0
    chapter = _CHAPTER_HEADING.match(line)
    if chapter:
        return 1 if chapter.group(1).lower() in {"chapter", "part"} else 2
    numbered = _NUMBERED_HEADING.match(line)
    if numbered:
        depth = numbered.group(1).count(".") + 1
        return min(depth, 4)
    if _ALL_CAPS_LINE.match(line) and (not next_line or next_line[:1].isupper() or len(line.split()) <= 8):
        words = line.split()
        if 1 <= len(words) <= 10:
            return 2
    if (
        len(line) <= 60
        and line[0].isupper()
        and not line.endswith((".", ",", ";"))
        and len(line.split()) <= 8
        and next_line
        and next_line[0].islower()
    ):
        return 3
    return 0


def _has_internal_tab(line: str) -> bool:
    return "\t" in line.strip()


def _starts_tab_table(lines: Sequence[str], index: int) -> bool:
    line = lines[index]
    if "\t" not in line or not line.strip():
        return False
    if _has_internal_tab(line):
        return True
    if index + 1 < len(lines) and _has_internal_tab(lines[index + 1]):
        return True
    return False


def _drop_empty_columns(rows: list[list[str]]) -> list[list[str]]:
    width = max((len(row) for row in rows), default=0)
    if width == 0:
        return []
    padded = [row + [""] * (width - len(row)) for row in rows]
    keep = [col for col in range(width) if any(row[col] for row in padded)]
    if not keep:
        return []
    return [[row[col] for col in keep] for row in padded]


def _consume_tab_table(lines: Sequence[str], start: int) -> tuple[list[list[str]], int]:
    rows: list[list[str]] = []
    i = start
    while i < len(lines):
        line = lines[i]
        if not line.strip():
            break
        if "\t" not in line:
            break
        rows.append([_clean_inline(cell) for cell in line.split("\t")])
        i += 1
    if len(rows) < 2:
        return [], 0
    compacted = _drop_empty_columns(rows)
    if len(compacted) < 2:
        return [], 0
    return compacted, i - start


def _looks_like_delimited_row(line: str) -> bool:
    if line.count("|") >= 2:
        return True
    if "\t" in line and line.count("\t") >= 1:
        return True
    return False


def _split_table_row(line: str) -> list[str]:
    stripped = line.strip()
    if "|" in stripped:
        if stripped.startswith("|"):
            stripped = stripped[1:]
        if stripped.endswith("|"):
            stripped = stripped[:-1]
        return [cell.strip() for cell in stripped.split("|")]
    if "\t" in line:
        return [cell.strip() for cell in line.split("\t")]
    return [cell.strip() for cell in re.split(r"\s{2,}", stripped) if cell.strip()]


def _consume_text_table(lines: Sequence[str], start: int) -> tuple[list[list[str]], int]:
    rows: list[list[str]] = []
    i = start
    width = 0
    while i < len(lines):
        stripped = lines[i].strip()
        if not stripped:
            break
        if _MD_TABLE_SEP.match(stripped):
            i += 1
            continue
        if not (_MD_TABLE_ROW.match(stripped) or _looks_like_delimited_row(stripped) or (rows and _split_table_row(stripped))):
            if not rows:
                return [], 0
            break
        cells = _split_table_row(stripped)
        if len(cells) < 2:
            if not rows:
                return [], 0
            break
        if width and abs(len(cells) - width) > 1:
            break
        width = max(width, len(cells))
        rows.append(cells)
        i += 1
    if len(rows) < 2:
        return [], 0
    return rows, i - start


# --- Word -------------------------------------------------------------------


def _docx_blocks(path: Path) -> list[Block]:
    try:
        from docx import Document
        from docx.oxml.ns import qn
        from docx.table import Table
        from docx.text.paragraph import Paragraph
    except ImportError as exc:
        raise ConversionError("python-docx is required to convert .docx files") from exc

    document = Document(str(path))
    blocks: list[Block] = []
    body = document.element.body
    for child in body.iterchildren():
        if child.tag == qn("w:p"):
            block = _docx_paragraph_block(Paragraph(child, document))
            if block:
                blocks.append(block)
        elif child.tag == qn("w:tbl"):
            rows = _docx_table_rows(Table(child, document))
            if rows:
                blocks.append(Block(kind="table", rows=rows))
    return blocks


def _docx_paragraph_block(paragraph) -> Block | None:
    text = _docx_paragraph_markdown(paragraph)
    if not text:
        return None
    style = (paragraph.style.name if paragraph.style is not None else "") or ""
    style_key = style.strip().lower()
    heading = _HEADING_STYLE.match(style_key)
    if heading:
        return Block(kind="heading", text=_strip_md_emphasis(text), level=int(heading.group(2)))
    if style_key in _TITLE_STYLES:
        level = 1 if style_key == "title" else 2
        return Block(kind="heading", text=_strip_md_emphasis(text), level=level)
    if _BULLET_STYLES.search(style_key) or _paragraph_is_list(paragraph, ordered=False):
        return Block(kind="list_item", text=text, ordered=False)
    if _NUMBER_STYLES.search(style_key) or _paragraph_is_list(paragraph, ordered=True):
        return Block(kind="list_item", text=text, ordered=True)
    if style_key.startswith("quote"):
        return Block(kind="quote", text=_strip_md_emphasis(text))
    outline = _docx_outline_level(paragraph)
    if outline is not None:
        return Block(kind="heading", text=_strip_md_emphasis(text), level=outline)
    return Block(kind="paragraph", text=text)


def _docx_outline_level(paragraph) -> int | None:
    ppr = paragraph._p.pPr  # noqa: SLF001 - python-docx exposes outline via XML
    if ppr is None or ppr.outlineLvl is None:
        return None
    try:
        return int(ppr.outlineLvl.val) + 1
    except (TypeError, ValueError):
        return None


def _paragraph_is_list(paragraph, ordered: bool) -> bool:
    ppr = paragraph._p.pPr  # noqa: SLF001
    if ppr is None or ppr.numPr is None:
        return False
    # Presence of numbering is enough to treat the paragraph as a list item.
    # Ordered vs bullet is refined from the style name when available.
    style = (paragraph.style.name if paragraph.style is not None else "") or ""
    if ordered:
        return bool(_NUMBER_STYLES.search(style)) or (
            not _BULLET_STYLES.search(style) and "num" in style.lower()
        )
    return bool(_BULLET_STYLES.search(style)) or not _NUMBER_STYLES.search(style)


def _docx_paragraph_markdown(paragraph) -> str:
    parts: list[str] = []
    for run in paragraph.runs:
        chunk = run.text.replace("\u00a0", " ")
        if not chunk:
            continue
        escaped = chunk
        if run.bold and run.italic:
            escaped = f"***{chunk.strip()}***" if chunk.strip() else chunk
            if chunk[:1].isspace() or chunk[-1:].isspace():
                escaped = chunk[: len(chunk) - len(chunk.lstrip())] + escaped + chunk[len(chunk.rstrip()) :]
        elif run.bold:
            escaped = f"**{chunk.strip()}**" if chunk.strip() else chunk
            if chunk[:1].isspace() or chunk[-1:].isspace():
                escaped = chunk[: len(chunk) - len(chunk.lstrip())] + escaped + chunk[len(chunk.rstrip()) :]
        elif run.italic:
            escaped = f"*{chunk.strip()}*" if chunk.strip() else chunk
            if chunk[:1].isspace() or chunk[-1:].isspace():
                escaped = chunk[: len(chunk) - len(chunk.lstrip())] + escaped + chunk[len(chunk.rstrip()) :]
        parts.append(escaped)
    text = "".join(parts) if parts else (paragraph.text or "")
    return _clean_inline(text)


def _docx_table_rows(table) -> list[list[str]]:
    rows: list[list[str]] = []
    for row in table.rows:
        cells = [_clean_inline(cell.text) for cell in row.cells]
        if any(cells):
            rows.append(cells)
    return _dedupe_merged_cells(rows)


def _dedupe_merged_cells(rows: list[list[str]]) -> list[list[str]]:
    """python-docx repeats merged-cell text; keep the first copy in each span."""
    cleaned: list[list[str]] = []
    for row in rows:
        out: list[str] = []
        prev = object()
        for cell in row:
            if cell and cell == prev:
                out.append("")
            else:
                out.append(cell)
            prev = cell
        cleaned.append(out)
    return cleaned


def _strip_md_emphasis(text: str) -> str:
    return text.replace("***", "").replace("**", "").replace("*", "")


# --- PDF --------------------------------------------------------------------


def _pdf_blocks(path: Path) -> list[Block]:
    try:
        import pdfplumber
    except ImportError as exc:
        raise ConversionError("pdfplumber is required to convert PDF files") from exc

    blocks: list[Block] = []
    with pdfplumber.open(str(path)) as pdf:
        font_sizes: list[float] = []
        pages_payload = []
        for page in pdf.pages:
            tables = page.find_tables() or []
            words = page.extract_words(extra_attrs=["size", "fontname"], keep_blank_chars=False) or []
            font_sizes.extend(float(word.get("size") or 0) for word in words if word.get("size"))
            pages_payload.append((page, tables, words))
        body_size = statistics.median(font_sizes) if font_sizes else 12.0
        heading_sizes = sorted(
            {round(size, 1) for size in font_sizes if size >= body_size * 1.18},
            reverse=True,
        )
        for _page, tables, words in pages_payload:
            blocks.extend(_pdf_page_blocks(tables, words, body_size, heading_sizes))
    return _merge_paragraph_blocks(blocks)


def _pdf_page_blocks(tables, words, body_size: float, heading_sizes: Sequence[float]) -> list[Block]:
    table_boxes = [tuple(table.bbox) for table in tables]
    free_words = [word for word in words if not _word_in_boxes(word, table_boxes)]
    lines = _group_words_into_lines(free_words)
    events: list[tuple[float, str, object]] = []
    for line in lines:
        events.append((line["top"], "line", line))
    for table in tables:
        events.append((float(table.bbox[1]), "table", table))
    events.sort(key=lambda item: item[0])

    blocks: list[Block] = []
    paragraph_lines: list[str] = []

    def flush_paragraph() -> None:
        nonlocal paragraph_lines
        if paragraph_lines:
            blocks.append(Block(kind="paragraph", text=" ".join(paragraph_lines)))
            paragraph_lines = []

    for _top, kind, payload in events:
        if kind == "table":
            flush_paragraph()
            extracted = payload.extract() or []
            rows = [[_clean_inline(cell or "") for cell in row] for row in extracted]
            rows = [row for row in rows if any(row)]
            if rows:
                blocks.append(Block(kind="table", rows=rows))
            continue
        line = payload
        text = _clean_inline(line["text"])
        if not text:
            continue
        level = _pdf_heading_level(line, body_size, heading_sizes)
        if level:
            flush_paragraph()
            blocks.append(Block(kind="heading", text=text, level=level))
            continue
        if _BULLET_LINE.match(text):
            flush_paragraph()
            ordered = bool(re.match(r"^\d+[.)]\s+", text))
            item = re.sub(r"^([-*+]|\d+[.)])\s+", "", text)
            blocks.append(Block(kind="list_item", text=item, ordered=ordered))
            continue
        if paragraph_lines and _line_starts_new_paragraph(line, paragraph_lines[-1]):
            flush_paragraph()
        paragraph_lines.append(text)
    flush_paragraph()
    return blocks


def _pdf_heading_level(line: dict, body_size: float, heading_sizes: Sequence[float]) -> int:
    size = float(line.get("size") or body_size)
    text = line["text"]
    if heading_sizes and size >= body_size * 1.18:
        rounded = round(size, 1)
        try:
            rank = heading_sizes.index(rounded)
        except ValueError:
            rank = 0
            for index, candidate in enumerate(heading_sizes):
                if rounded >= candidate - 0.15:
                    rank = index
                    break
        return min(rank + 1, 4)
    if line.get("bold") and len(text.split()) <= 12 and not text.endswith("."):
        return 3
    return _plain_heading_level(text, "")


def _line_starts_new_paragraph(line: dict, previous_text: str) -> bool:
    gap = float(line.get("gap_before") or 0)
    size = float(line.get("size") or 12)
    if gap > size * 0.85:
        return True
    return previous_text.endswith((".", "?", "!")) and line["text"][:1].isupper() and gap > size * 0.35


def _word_in_boxes(word: dict, boxes: Iterable[tuple[float, float, float, float]]) -> bool:
    cx = (float(word["x0"]) + float(word["x1"])) / 2
    cy = (float(word["top"]) + float(word["bottom"])) / 2
    for x0, top, x1, bottom in boxes:
        if x0 - 1 <= cx <= x1 + 1 and top - 1 <= cy <= bottom + 1:
            return True
    return False


def _group_words_into_lines(words: Sequence[dict]) -> list[dict]:
    if not words:
        return []
    ordered = sorted(words, key=lambda word: (round(float(word["top"]), 1), float(word["x0"])))
    lines: list[list[dict]] = []
    for word in ordered:
        if lines and abs(float(word["top"]) - float(lines[-1][0]["top"])) <= 3:
            lines[-1].append(word)
        else:
            lines.append([word])
    result: list[dict] = []
    prev_bottom = None
    for group in lines:
        group.sort(key=lambda word: float(word["x0"]))
        text = " ".join(word["text"] for word in group)
        sizes = [float(word.get("size") or 0) for word in group if word.get("size")]
        fonts = " ".join(str(word.get("fontname") or "") for word in group).lower()
        top = min(float(word["top"]) for word in group)
        bottom = max(float(word["bottom"]) for word in group)
        gap = 0.0 if prev_bottom is None else max(0.0, top - prev_bottom)
        result.append(
            {
                "text": text,
                "size": statistics.median(sizes) if sizes else 12.0,
                "bold": "bold" in fonts or "black" in fonts,
                "top": top,
                "bottom": bottom,
                "gap_before": gap,
            }
        )
        prev_bottom = bottom
    return result


def _merge_paragraph_blocks(blocks: Sequence[Block]) -> list[Block]:
    merged: list[Block] = []
    for block in blocks:
        if (
            merged
            and block.kind == "paragraph"
            and merged[-1].kind == "paragraph"
            and not merged[-1].text.endswith((".", "?", "!", ":"))
        ):
            merged[-1].text = f"{merged[-1].text} {block.text}"
        else:
            merged.append(block)
    return merged


# --- CLI --------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m corpusfit.convert",
        description="Convert a Word, PDF, plain-text, or .tab document to Markdown.",
    )
    parser.add_argument("input", help="Path to a .docx, .pdf, .md, .txt, or .tab file")
    parser.add_argument(
        "-o",
        "--output",
        help="Write Markdown to this path (defaults to stdout)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        markdown = convert_file(args.input)
    except ConversionError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # pragma: no cover - unexpected IO/parser failures
        print(f"error: failed to convert {args.input}: {exc}", file=sys.stderr)
        return 1
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(markdown, encoding="utf-8")
    else:
        sys.stdout.write(markdown)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
