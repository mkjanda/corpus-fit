"""Tests for PDF page counts and the 2500-page upload estimate."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from corpusfit.pages import (  # noqa: E402
    CHARS_PER_PAGE,
    PAGE_LIMIT,
    PageLimitError,
    enforce_combined_page_limit,
    enforce_page_limit,
    estimate_pages_from_text,
    measure_file,
)


class PageCountTests(unittest.TestCase):
    def test_character_estimate(self) -> None:
        self.assertEqual(estimate_pages_from_text("hello"), 1)
        self.assertEqual(estimate_pages_from_text("a" * CHARS_PER_PAGE), 1)
        self.assertEqual(estimate_pages_from_text("a" * (CHARS_PER_PAGE + 1)), 2)
        self.assertEqual(estimate_pages_from_text("  "), 0)

    def test_text_file_uses_estimate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "notes.txt"
            path.write_text("CorpusFit notes.\n" * 20, encoding="utf-8")
            measured = measure_file(path)
        self.assertEqual(measured.method, "character-estimate")
        self.assertGreaterEqual(measured.pages, 1)

    def test_tab_file_uses_3000_char_estimate_case_insensitively(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            short_tab = Path(tmp) / "glossary.tab"
            short_tab.write_text("Term\tDefinition\nPiston\tEngine part\n", encoding="utf-8")
            measured_short = measure_file(short_tab)

            long_tab = Path(tmp) / "RECORDS.TAB"
            # Construct a single-column-free prose .tab whose normalized text crosses 3,000 chars.
            long_tab.write_text(("a" * CHARS_PER_PAGE) + "b\n", encoding="utf-8")
            measured_long = measure_file(long_tab)

            empty_tab = Path(tmp) / "empty.tab"
            empty_tab.write_text("   \t  \n", encoding="utf-8")
            measured_empty = measure_file(empty_tab)

        self.assertEqual(measured_short.method, "character-estimate")
        self.assertEqual(measured_short.pages, 1)
        self.assertEqual(measured_long.method, "character-estimate")
        self.assertEqual(measured_long.characters, CHARS_PER_PAGE + 2)  # trailing newline
        self.assertEqual(measured_long.pages, 2)
        self.assertEqual(measured_empty.method, "character-estimate")
        self.assertEqual(measured_empty.pages, 0)

    def test_unsupported_suffix_error_lists_tab(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "sheet.xlsx"
            bad.write_bytes(b"not supported")
            with self.assertRaises(PageLimitError) as raised:
                measure_file(bad)
        self.assertIn(".tab", str(raised.exception))

    def test_page_counts_payload_includes_tab(self) -> None:
        from corpusfit.pipeline import page_counts_payload

        with tempfile.TemporaryDirectory() as tmp:
            tab_path = Path(tmp) / "items.tab"
            tab_path.write_text("Item\tValue\nAlpha\t1\nBeta\t2\n", encoding="utf-8")
            payload = page_counts_payload([tab_path])
        self.assertEqual(payload["limit"], 2500)
        self.assertEqual(payload["total_pages"], 1)
        self.assertFalse(payload["over_limit"])
        self.assertEqual(payload["files"][0]["filename"], "items.tab")
        self.assertEqual(payload["files"][0]["method"], "character-estimate")

    def test_limit(self) -> None:
        self.assertEqual(PAGE_LIMIT, 2500)
        enforce_page_limit(2500)
        with self.assertRaises(PageLimitError):
            enforce_page_limit(2501)

    def test_upload_routes_accept_one_file_per_page(self) -> None:
        from unittest.mock import patch

        from fastapi.testclient import TestClient

        from corpusfit.app import app
        from corpusfit.pipeline import BuildResult

        files = [("files", (f"{i}.txt", b"a", "text/plain")) for i in range(PAGE_LIMIT)]
        types = ["narrative"] * PAGE_LIMIT
        built = BuildResult(
            corpus_id=99,
            document_count=PAGE_LIMIT,
            chunk_count=PAGE_LIMIT,
            page_count=PAGE_LIMIT,
            reconstruction_loss=0.01,
            stub_embeddings=True,
            elapsed_ms=1,
        )
        client = TestClient(app)

        counted = client.post("/pages", files=files)
        self.assertEqual(counted.status_code, 200)
        self.assertEqual(counted.json()["total_pages"], PAGE_LIMIT)
        self.assertFalse(counted.json()["over_limit"])

        preview = client.post("/chunk-counts", files=files)
        self.assertEqual(preview.status_code, 200)
        self.assertEqual(len(preview.json()["files"]), PAGE_LIMIT)

        with (
            patch("corpusfit.app.build_collection", return_value=built) as build,
            patch("corpusfit.app.increment_collection", return_value=built) as increment,
        ):
            for route, extra, mock in (
                ("/collections/build", {}, build),
                ("/collections/increment", {"corpus_id": "99"}, increment),
            ):
                response = client.post(
                    route,
                    data={"session_id": "sess-1", "document_types": types, **extra},
                    files=files,
                )
                self.assertEqual(response.status_code, 200)
                self.assertEqual(len(mock.call_args.args[0]), PAGE_LIMIT)
                self.assertEqual(len(mock.call_args.kwargs["document_types"]), PAGE_LIMIT)

        too_many = client.post("/pages", files=[*files, ("files", ("x.txt", b"a"))])
        self.assertEqual(too_many.status_code, 400)

    def test_combined_limit_includes_trained_pages(self) -> None:
        self.assertEqual(enforce_combined_page_limit(2498, 2), 2500)
        with self.assertRaises(PageLimitError) as raised:
            enforce_combined_page_limit(2498, 3)
        self.assertIn("already trained", str(raised.exception))

    def test_measure_file_streams_text_and_tab_without_running_convert_file(self) -> None:
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as tmp:
            tab_path = Path(tmp) / "large.tab"
            # Include CRLF and UTF-8 BOM to verify streaming newline/BOM handling.
            tab_path.write_bytes(
                ("Term\tBody\r\n" + ("alpha\tbeta\r\n" * 400)).encode("utf-8-sig")
            )
            with patch(
                "corpusfit.pages.convert_file",
                side_effect=AssertionError("convert_file should not run for .tab measurement"),
            ):
                measured = measure_file(tab_path)
        self.assertEqual(measured.method, "character-estimate")
        self.assertEqual(measured.pages, 2)
        self.assertIsNone(measured.markdown)

    def test_measure_file_caches_docx_markdown_when_requested_and_skips_pdf_extraction(self) -> None:
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as tmp:
            docx_path = Path(tmp) / "brief.docx"
            docx_path.write_bytes(b"fake-docx")
            pdf_path = Path(tmp) / "slides.pdf"
            pdf_path.write_bytes(b"%PDF-1.4")

            with patch("corpusfit.pages.convert_file", return_value="# Brief\n\nBody.\n") as conv:
                kept = measure_file(docx_path, keep_markdown=True)
                discarded = measure_file(docx_path, keep_markdown=False)
            self.assertEqual(conv.call_count, 2)
            self.assertEqual(kept.markdown, "# Brief\n\nBody.\n")
            self.assertIsNone(discarded.markdown)

            with patch("corpusfit.pages.count_pdf_pages", return_value=7) as count_pdf:
                pdf_measured = measure_file(pdf_path, keep_markdown=True)
            count_pdf.assert_called_once()
            self.assertEqual(pdf_measured.pages, 7)
            self.assertEqual(pdf_measured.method, "pdf-pages")


if __name__ == "__main__":
    unittest.main()
