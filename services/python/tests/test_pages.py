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
