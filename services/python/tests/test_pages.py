"""Tests for PDF page counts and the 50-page upload estimate."""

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
        self.assertEqual(payload["total_pages"], 1)
        self.assertFalse(payload["over_limit"])
        self.assertEqual(payload["files"][0]["filename"], "items.tab")
        self.assertEqual(payload["files"][0]["method"], "character-estimate")

    def test_limit(self) -> None:
        enforce_page_limit(PAGE_LIMIT)
        with self.assertRaises(PageLimitError):
            enforce_page_limit(PAGE_LIMIT + 1)

    def test_combined_limit_includes_trained_pages(self) -> None:
        self.assertEqual(enforce_combined_page_limit(48, 2), 50)
        with self.assertRaises(PageLimitError) as raised:
            enforce_combined_page_limit(48, 3)
        self.assertIn("already trained", str(raised.exception))


if __name__ == "__main__":
    unittest.main()
