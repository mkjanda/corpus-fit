"""Tests for document-to-Markdown conversion."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from corpusfit.convert import convert_file, convert_text, main  # noqa: E402


SAMPLE_TEXT = """\
CorpusFit   Collection   Notes
==============================

Overview
--------
This document   describes   a  sample   collection.

1. Ingestion
Documents are cleaned before they are embedded.

Name | Format | Pages
-----|--------|------
Britannica | PDF | 12
Handbook | DOCX | 4

- Keep source headings
- Collapse extra whitespace
"""


class ConvertTextTests(unittest.TestCase):
    def test_plain_text_structure_and_whitespace(self) -> None:
        markdown = convert_text(SAMPLE_TEXT)
        self.assertIn("# CorpusFit Collection Notes", markdown)
        self.assertIn("## Overview", markdown)
        self.assertIn("# 1. Ingestion", markdown)
        self.assertIn("| Name | Format | Pages |", markdown)
        self.assertIn("| Britannica | PDF | 12 |", markdown)
        self.assertIn("- Keep source headings", markdown)
        self.assertNotIn("   ", markdown)
        self.assertIn("This document describes a sample collection.", markdown)


class ConvertFileTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_text_file(self) -> None:
        path = self.dir / "sample.txt"
        path.write_text(SAMPLE_TEXT, encoding="utf-8")
        markdown = convert_file(path)
        self.assertIn("# CorpusFit Collection Notes", markdown)
        self.assertIn("| Handbook | DOCX | 4 |", markdown)

    def test_docx_file(self) -> None:
        from docx import Document

        path = self.dir / "sample.docx"
        document = Document()
        document.add_heading("Collection Guide", level=1)
        document.add_heading("Sources", level=2)
        document.add_paragraph("Upload   Word   files  with  extra   spaces.")
        table = document.add_table(rows=3, cols=2)
        table.rows[0].cells[0].text = "Field"
        table.rows[0].cells[1].text = "Value"
        table.rows[1].cells[0].text = "Format"
        table.rows[1].cells[1].text = "DOCX"
        table.rows[2].cells[0].text = "Owner"
        table.rows[2].cells[1].text = "CorpusFit"
        document.add_paragraph("Keep headings", style="List Bullet")
        document.save(path)

        markdown = convert_file(path)
        self.assertIn("# Collection Guide", markdown)
        self.assertIn("## Sources", markdown)
        self.assertIn("Upload Word files with extra spaces.", markdown)
        self.assertIn("| Field | Value |", markdown)
        self.assertIn("| Format | DOCX |", markdown)
        self.assertIn("- Keep headings", markdown)

    def test_pdf_file(self) -> None:
        path = self.dir / "sample.pdf"
        _write_sample_pdf(path)
        markdown = convert_file(path)
        self.assertTrue(markdown.strip())
        self.assertIn("CorpusFit PDF Sample", markdown)
        self.assertRegex(markdown, r"(?m)^#+ .*CorpusFit PDF Sample")
        self.assertIn("Methods", markdown)
        self.assertIn("PDF", markdown)
        self.assertIn("|", markdown)

    def test_cli_writes_output(self) -> None:
        source = self.dir / "cli.txt"
        dest = self.dir / "out" / "cli.md"
        source.write_text("Title\n=====\n\nHello   world.\n", encoding="utf-8")
        code = main([str(source), "-o", str(dest)])
        self.assertEqual(code, 0)
        written = dest.read_text(encoding="utf-8")
        self.assertIn("# Title", written)
        self.assertIn("Hello world.", written)


def _write_sample_pdf(path: Path) -> None:
    """Write a small PDF with a heading, body, and table using a minimal generator."""
    try:
        from reportlab.lib.pagesizes import letter
        from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
        from reportlab.lib.styles import getSampleStyleSheet
        from reportlab.lib import colors
    except ImportError:
        path.write_bytes(_minimal_pdf_bytes())
        return

    styles = getSampleStyleSheet()
    doc = SimpleDocTemplate(str(path), pagesize=letter)
    table = Table(
        [["Format", "Pages"], ["PDF", "3"], ["Notes", "Sample"]],
        hAlign="LEFT",
    )
    table.setStyle(
        TableStyle(
            [
                ("GRID", (0, 0), (-1, -1), 0.5, colors.black),
                ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
            ]
        )
    )
    story = [
        Paragraph("CorpusFit PDF Sample", styles["Title"]),
        Spacer(1, 12),
        Paragraph("Methods", styles["Heading2"]),
        Paragraph("Extract text from each page and keep table cells together.", styles["Normal"]),
        Spacer(1, 12),
        table,
    ]
    doc.build(story)


def _minimal_pdf_bytes() -> bytes:
    """Fallback one-page PDF with a large title, subheading, body, and a text table."""
    content = """BT
/F1 24 Tf
72 720 Td
(CorpusFit PDF Sample) Tj
/F1 16 Tf
0 -36 Td
(Methods) Tj
/F1 12 Tf
0 -28 Td
(Extract text from each page and keep table cells together.) Tj
0 -36 Td
(Format     Pages) Tj
0 -18 Td
(PDF        3) Tj
0 -18 Td
(Notes      Sample) Tj
ET
"""
    stream = content.encode("latin-1")
    objects = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        (
            b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >> endobj\n"
        ),
        b"4 0 obj << /Length %d >> stream\n" % len(stream) + stream + b"endstream endobj\n",
        b"5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objects:
        offsets.append(len(out))
        out.extend(obj)
    xref = len(out)
    out.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    out.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        out.extend(f"{offset:010d} 00000 n \n".encode("ascii"))
    out.extend(
        (
            f"trailer << /Size {len(objects) + 1} /Root 1 0 R >>\n"
            f"startxref\n{xref}\n%%EOF\n"
        ).encode("ascii")
    )
    return bytes(out)


if __name__ == "__main__":
    unittest.main()
