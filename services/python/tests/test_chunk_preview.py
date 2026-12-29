from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from fastapi.testclient import TestClient

from corpusfit import chunk_preview
from corpusfit.app import app
from corpusfit.chunk import DOCUMENT_TYPE_TOKENS, chunk_markdown


class ChunkPreviewTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.text = " ".join(f"word{i}" for i in range(2000)) + "\r\nThe end."

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_counts_match_chunker_for_every_size(self) -> None:
        counts = chunk_preview.chunk_counts_for_markdown(self.text)
        cleaned = self.text.replace("\r\n", "\n")
        for doc_type in DOCUMENT_TYPE_TOKENS:
            self.assertEqual(
                counts[doc_type], len(chunk_markdown(cleaned, document_type=doc_type))
            )
        self.assertGreater(counts["narrative"], counts["web_page"])
        self.assertGreater(counts["web_page"], counts["analytical"])

    def test_unreadable_and_oversized_files_have_no_counts(self) -> None:
        bad = self.root / "bad.xyz"
        bad.write_bytes(b"nope")
        good = self.root / "good.md"
        good.write_text(self.text)
        rows = chunk_preview.preview_chunk_counts([bad, good])
        self.assertIsNone(rows[0]["chunk_counts"])
        self.assertIsNotNone(rows[1]["chunk_counts"])
        with mock.patch.object(chunk_preview, "MAX_PREVIEW_CHARACTERS", 10):
            capped = chunk_preview.preview_chunk_counts([good])[0]
        self.assertIsNone(capped["chunk_counts"])
        self.assertGreater(capped["characters"], 10)

    def test_endpoint_returns_rows_in_upload_order(self) -> None:
        client = TestClient(app)
        response = client.post(
            "/chunk-counts",
            files=[
                ("files", ("a.md", self.text.encode(), "text/markdown")),
                ("files", ("a.md", b"short", "text/markdown")),
            ],
        )
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual([row["filename"] for row in body["files"]], ["a.md", "a.md"])
        self.assertEqual(
            body["files"][0]["chunk_counts"],
            chunk_preview.chunk_counts_for_markdown(self.text),
        )
        self.assertEqual(body["files"][1]["chunk_counts"]["narrative"], 1)
        self.assertEqual(body["threshold"], 10_000)

    def test_health_reports_configured_threshold(self) -> None:
        with mock.patch.dict(os.environ, {"CORPUSFIT_TIERED_CHUNK_THRESHOLD": "42"}):
            body = TestClient(app).get("/health").json()
        self.assertEqual(body["pca_chunk_threshold"], 42)


if __name__ == "__main__":
    unittest.main()
