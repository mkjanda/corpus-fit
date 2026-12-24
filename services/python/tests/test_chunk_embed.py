"""Tests for Markdown chunking, local Qwen embeddings, and ingest helpers."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from corpusfit.chunk import chunk_markdown  # noqa: E402
from corpusfit.ingest import _insert_document, connect, load_cleaned_markdown  # noqa: E402
from corpusfit.qwen_embed import (  # noqa: E402
    EmbeddingError,
    _assert_local_url,
    _fit_dimension,
    embed_texts,
    qwen_reachable,
)


SAMPLE_MARKDOWN = """\
# Collection Guide

This cleaned document describes a sample corpus.

## Sources

Britannica and a short handbook are included.

- Keep source headings
- Collapse extra whitespace
"""


class ChunkMarkdownTests(unittest.TestCase):
    def test_chunks_cover_markdown_and_record_offsets(self) -> None:
        chunks = chunk_markdown(SAMPLE_MARKDOWN, max_chars=80)
        self.assertGreater(len(chunks), 1)
        rebuilt = "".join(chunk.body for chunk in chunks)
        self.assertEqual(rebuilt, SAMPLE_MARKDOWN)
        for chunk in chunks:
            self.assertEqual(SAMPLE_MARKDOWN[chunk.offset : chunk.offset + len(chunk.body)], chunk.body)
            self.assertEqual(chunk.metadata, {"offset": chunk.offset})
            self.assertLessEqual(len(chunk.body), 80)

    def test_empty_markdown_yields_no_chunks(self) -> None:
        self.assertEqual(chunk_markdown(""), [])

    def test_short_markdown_is_one_chunk_at_offset_zero(self) -> None:
        chunks = chunk_markdown("# Title\n", max_chars=1200)
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].offset, 0)
        self.assertEqual(chunks[0].body, "# Title\n")


class LocalQwenGuardTests(unittest.TestCase):
    def test_rejects_non_local_embedding_host(self) -> None:
        with self.assertRaises(EmbeddingError):
            _assert_local_url("https://example.com/v1/embeddings")

    def test_accepts_loopback_qwen_url(self) -> None:
        _assert_local_url("http://127.0.0.1:11434/v1/embeddings")

    def test_prefix_truncates_matryoshka_vector(self) -> None:
        fitted = _fit_dimension([0.1] * 1600)
        self.assertEqual(len(fitted), 1500)


class IngestHelperTests(unittest.TestCase):
    def test_insert_starts_corpus_and_stores_offset_metadata(self) -> None:
        chunks = chunk_markdown("# Title\n\nBody text.\n", max_chars=1200)
        vectors = [[0.0] * 1500]
        cursor = MagicMock()
        cursor.lastrowid = 0

        def execute(sql, params=None):
            if sql.startswith("INSERT INTO corpus"):
                cursor.lastrowid = 11
            elif sql.startswith("INSERT INTO documents"):
                cursor.lastrowid = 22

        cursor.execute.side_effect = execute
        conn = MagicMock()
        conn.cursor.return_value.__enter__.return_value = cursor
        conn.cursor.return_value.__exit__.return_value = False

        result = _insert_document(conn, "guide.md", "# Title\n\nBody text.\n", chunks, vectors)
        self.assertEqual(result.corpus_id, 11)
        self.assertEqual(result.document_id, 22)
        statements = [call.args[0] for call in cursor.execute.call_args_list]
        insert_corpus = next(sql for sql in statements if sql.startswith("INSERT INTO corpus"))
        self.assertIn("NOW()", insert_corpus)
        self.assertIn("NULL", insert_corpus)
        document_sql = next(sql for sql in statements if sql.startswith("INSERT INTO documents"))
        self.assertIn("page_count", document_sql)
        chunk_call = cursor.execute.call_args_list[-1]
        self.assertIn("document_id", chunk_call.args[0])
        metadata = json.loads(chunk_call.args[1][3])
        self.assertEqual(metadata, {"offset": 0})

    def test_load_markdown_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "guide.md"
            path.write_text(SAMPLE_MARKDOWN, encoding="utf-8")
            filename, markdown = load_cleaned_markdown(path)
        self.assertEqual(filename, "guide.md")
        self.assertEqual(markdown, SAMPLE_MARKDOWN)


def _database_available() -> bool:
    conn = None
    try:
        conn = connect()
        conn.ping(reconnect=False)
        return True
    except Exception:
        return False
    finally:
        if conn is not None:
            conn.close()


@unittest.skipUnless(_database_available(), "local MariaDB is not reachable or login failed")
class LiveDatabaseIngestTests(unittest.TestCase):
    def test_ingest_sets_corpus_document_and_chunk_rows(self) -> None:
        from corpusfit.ingest import ingest_markdown

        markdown = SAMPLE_MARKDOWN
        result = ingest_markdown(markdown, "guide.md")
        conn = connect()
        mark = "?" if getattr(conn, "corpusfit_paramstyle", "format") == "qmark" else "%s"
        try:
            with conn.cursor() as cursor:
                cursor.execute(
                    f"SELECT session_id, last_access FROM corpus WHERE id = {mark}",
                    (result.corpus_id,),
                )
                session_id, last_access = cursor.fetchone()
                self.assertIsNone(session_id)
                self.assertIsNotNone(last_access)
                cursor.execute(
                    f"SELECT filename, corpus_id, markdown FROM documents WHERE id = {mark}",
                    (result.document_id,),
                )
                filename, corpus_id, stored = cursor.fetchone()
                self.assertEqual(filename, "guide.md")
                self.assertEqual(corpus_id, result.corpus_id)
                self.assertEqual(stored, markdown)
                cursor.execute(
                    f"SELECT body, metadata FROM chunks WHERE document_id = {mark} ORDER BY id",
                    (result.document_id,),
                )
                rows = cursor.fetchall()
        finally:
            conn.close()
        self.assertEqual(len(rows), result.chunk_count)
        rebuilt = []
        for body, metadata in rows:
            payload = json.loads(metadata) if isinstance(metadata, str) else metadata
            offset = payload["offset"]
            self.assertEqual(markdown[offset : offset + len(body)], body)
            rebuilt.append(body)
        self.assertEqual("".join(rebuilt), markdown)


@unittest.skipUnless(qwen_reachable(), "local Qwen is not listening on 127.0.0.1:11434")
class LiveQwenEmbedTests(unittest.TestCase):
    def test_embed_sample_chunk_is_1500d(self) -> None:
        vectors = embed_texts(["CorpusFit cleaned Markdown chunk."])
        self.assertEqual(len(vectors), 1)
        self.assertEqual(len(vectors[0]), 1500)


if __name__ == "__main__":
    unittest.main()
