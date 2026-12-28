"""Tests for resume-safe Voyage re-embed into chunks.vector_full."""

from __future__ import annotations

import email.message
import io
import json
import os
import sys
import unittest
import urllib.error
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from corpusfit.fit import FitError, main as fit_main  # noqa: E402
from corpusfit.ingest import VECTOR_BLOB_MAGIC, encode_vector_blob  # noqa: E402
from corpusfit.reembed import (  # noqa: E402
    MISSING_VECTOR_FULL_ERROR,
    reembed_corpus,
    require_chunks_vector_full,
    write_vector_full,
)
from corpusfit.voyage_embed import (  # noqa: E402
    VOYAGE_API_URL,
    embed_texts as voyage_embed_texts,
)


class _FakeCursor:
    def __init__(self, conn: "_FakeConn") -> None:
        self._conn = conn
        self._rows: list = []
        self._one = None
        self.rowcount = 0
        self.executed: list[tuple[str, tuple | None]] = []

    def execute(self, sql, params=None):
        self._conn.record(sql, params)
        self.executed.append((sql, params))
        self._rows = []
        self._one = None
        self.rowcount = 0
        normalized = " ".join(str(sql).split())
        lowered = normalized.lower()

        if not self._conn.has_vector_full and "vector_full" in lowered:
            raise RuntimeError("Unknown column 'chunks.vector_full' in 'field list'")

        if lowered.startswith("select chunks.vector_full from chunks limit 0"):
            return

        if "count(*)" in lowered and "vector_full" in lowered:
            corpus_id = int(params[0])
            rows = [row for row in self._conn.chunks if row["corpus_id"] == corpus_id]
            populated = sum(1 for row in rows if row["vector_full"] is not None)
            self._one = (len(rows), populated)
            return

        if "select chunks.id, chunks.body" in lowered:
            corpus_id, last_id, limit = (int(params[0]), int(params[1]), int(params[2]))
            pending = [
                (row["id"], row["body"])
                for row in self._conn.chunks
                if row["corpus_id"] == corpus_id
                and row["id"] > last_id
                and row["vector_full"] is None
            ]
            pending.sort(key=lambda item: item[0])
            self._rows = pending[:limit]
            return

        if lowered.startswith("update chunks set vector_full"):
            blob, chunk_id = params
            for row in self._conn.chunks:
                if row["id"] == int(chunk_id) and row["vector_full"] is None:
                    row["vector_full"] = blob
                    self.rowcount = 1
                    break
            return

        raise AssertionError(f"unexpected SQL in re-embed test: {sql}")

    def executemany(self, sql, seq_of_params):
        for params in seq_of_params:
            self.execute(sql, params)

    def fetchone(self):
        return self._one

    def fetchall(self):
        return list(self._rows)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


class _FakeConn:
    def __init__(self, chunks: list[dict], *, has_vector_full: bool = True) -> None:
        self.chunks = chunks
        self.has_vector_full = has_vector_full
        self.corpusfit_paramstyle = "qmark"
        self.sql_log: list[str] = []
        self.commits = 0
        self.closed = False

    def record(self, sql, params=None) -> None:
        self.sql_log.append(str(sql))

    def cursor(self):
        return _FakeCursor(self)

    def commit(self) -> None:
        self.commits += 1

    def rollback(self) -> None:
        return None

    def close(self) -> None:
        self.closed = True


def _chunk(
    chunk_id: int,
    corpus_id: int,
    body: str,
    *,
    vector_full=None,
    vector_1500="keep-1500",
    vector_256="keep-256",
    vector_32="keep-32",
) -> dict:
    return {
        "id": chunk_id,
        "corpus_id": corpus_id,
        "body": body,
        "vector_full": vector_full,
        "vector_1500": vector_1500,
        "vector_256": vector_256,
        "vector_32": vector_32,
    }


def _embed_1024(texts):
    return [[float(index + 1)] + [0.0] * 1023 for index, _text in enumerate(texts)]


class ReembedCorpusTests(unittest.TestCase):
    def test_reembed_writes_cfv1_vector_full_and_preserves_other_columns(self) -> None:
        chunks = [
            _chunk(10, 1, "What is a piston?"),
            _chunk(11, 1, "A piston is a sliding plug."),
        ]
        conn = _FakeConn(chunks)
        result = reembed_corpus(1, connection=conn, embed_fn=_embed_1024, page_size=8)

        self.assertEqual(result.corpus_id, 1)
        self.assertEqual(result.written, 2)
        self.assertEqual(result.skipped, 0)
        self.assertEqual(result.remaining, 0)
        self.assertEqual(result.embedding_dim, 1024)
        self.assertGreaterEqual(conn.commits, 1)

        expected_bodies = ("What is a piston?", "A piston is a sliding plug.")
        for row, expected_first, expected_body in zip(chunks, (1.0, 2.0), expected_bodies):
            blob = row["vector_full"]
            self.assertIsInstance(blob, (bytes, bytearray))
            self.assertTrue(blob.startswith(VECTOR_BLOB_MAGIC))
            decoded = np.frombuffer(blob[len(VECTOR_BLOB_MAGIC) :], dtype="<f4")
            self.assertEqual(decoded.shape, (1024,))
            self.assertAlmostEqual(float(decoded[0]), expected_first)
            self.assertEqual(row["body"], expected_body)
            self.assertEqual(row["vector_1500"], "keep-1500")
            self.assertEqual(row["vector_256"], "keep-256")
            self.assertEqual(row["vector_32"], "keep-32")

        joined = "\n".join(conn.sql_log).lower()
        self.assertNotIn("delete ", joined)
        self.assertNotIn("vector_1500", joined)
        self.assertNotIn("vector_256", joined)
        self.assertNotIn("vector_32", joined)
        self.assertNotIn("set body", joined)
        self.assertTrue(any("update chunks set vector_full" in sql.lower() for sql in conn.sql_log))

    def test_resume_skips_rows_that_already_have_vector_full(self) -> None:
        existing = encode_vector_blob([0.5] * 1024)
        chunks = [
            _chunk(1, 1, "already done", vector_full=existing),
            _chunk(2, 1, "still pending"),
        ]
        seen: list[list[str]] = []

        def embed(texts):
            seen.append(list(texts))
            return _embed_1024(texts)

        conn = _FakeConn(chunks)
        result = reembed_corpus(1, connection=conn, embed_fn=embed, page_size=8)
        self.assertEqual(result.skipped, 1)
        self.assertEqual(result.written, 1)
        self.assertEqual(result.remaining, 0)
        self.assertEqual(seen, [["still pending"]])
        self.assertEqual(chunks[0]["vector_full"], existing)
        self.assertTrue(chunks[1]["vector_full"].startswith(VECTOR_BLOB_MAGIC))

    def test_missing_vector_full_column_fails_clearly(self) -> None:
        conn = _FakeConn([_chunk(1, 1, "body")], has_vector_full=False)
        with self.assertRaises(FitError) as ctx:
            reembed_corpus(1, connection=conn, embed_fn=_embed_1024)
        self.assertEqual(str(ctx.exception), MISSING_VECTOR_FULL_ERROR)
        self.assertIn("vector_1500", str(ctx.exception))
        self.assertIsNone(conn.chunks[0]["vector_full"])
        self.assertFalse(any(sql.lower().startswith("update ") for sql in conn.sql_log))

    def test_corpus_id_1_is_allowed(self) -> None:
        conn = _FakeConn([_chunk(5, 1, "Britannica chunk")])
        with patch(
            "corpusfit.ingest.assert_mutable_corpus_id",
            side_effect=AssertionError("re-embed must not call ingest protection"),
        ):
            result = reembed_corpus(1, connection=conn, embed_fn=_embed_1024)
        self.assertEqual(result.written, 1)
        self.assertEqual(result.remaining, 0)

    def test_write_vector_full_does_not_overwrite_populated_rows(self) -> None:
        existing = encode_vector_blob([0.25] * 4)
        chunks = [_chunk(9, 1, "keep", vector_full=existing)]
        conn = _FakeConn(chunks)
        written = write_vector_full(conn, [9], [[0.9] * 4])
        self.assertEqual(written, 0)
        self.assertEqual(chunks[0]["vector_full"], existing)

    def test_require_vector_full_probe_succeeds_when_column_exists(self) -> None:
        conn = _FakeConn([])
        require_chunks_vector_full(conn)


class ReembedCliTests(unittest.TestCase):
    def test_cli_reembed_requires_corpus_id_and_rejects_stage_combo(self) -> None:
        stderr = io.StringIO()
        with redirect_stderr(stderr):
            missing = fit_main(["--reembed"])
        self.assertEqual(missing, 2)
        self.assertIn("--corpus-id", stderr.getvalue())

        stderr_combo = io.StringIO()
        with redirect_stderr(stderr_combo):
            combo = fit_main(["--corpus-id", "1", "--reembed", "--stage", "both"])
        self.assertEqual(combo, 2)
        self.assertIn("--reembed cannot be combined", stderr_combo.getvalue())

    def test_cli_reembed_corpus_1_prints_remaining_zero(self) -> None:
        chunks = [_chunk(3, 1, "cli body")]
        conn = _FakeConn(chunks)
        stdout = io.StringIO()
        with (
            patch("corpusfit.reembed.connect", return_value=conn),
            patch("corpusfit.reembed.reembed_corpus", wraps=reembed_corpus),
            patch("corpusfit.reembed._default_embed_fn", side_effect=_embed_1024),
            patch(
                "corpusfit.reembed.active_embedding_info",
                return_value={
                    "provider": "voyage",
                    "model": "voyage-4-large",
                    "dim": 1024,
                    "stub": False,
                },
            ),
            patch("corpusfit.reembed.active_embed_batch_size", return_value=128),
            redirect_stdout(stdout),
        ):
            code = fit_main(["--corpus-id", "1", "--reembed"])
        self.assertEqual(code, 0)
        output = stdout.getvalue()
        self.assertIn("reembed corpus_id=1", output)
        self.assertIn("remaining=0", output)
        self.assertIn("provider=voyage", output)
        self.assertIn("model=voyage-4-large", output)
        self.assertTrue(chunks[0]["vector_full"].startswith(VECTOR_BLOB_MAGIC))


class ReembedVoyageRetryTests(unittest.TestCase):
    def test_reembed_retries_http_429_without_forcing_unpaid_pace(self) -> None:
        sleeps: list[float] = []
        calls = {"n": 0}

        def fake_urlopen(req, **kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                headers = email.message.Message()
                headers["Retry-After"] = "1.25"
                raise urllib.error.HTTPError(
                    VOYAGE_API_URL,
                    429,
                    "HTTP 429",
                    headers,
                    io.BytesIO(b'{"detail":"rate limit"}'),
                )
            body = json.loads(req.data.decode("utf-8"))
            dim = body["output_dimension"]
            payload = {
                "data": [
                    {"index": i, "embedding": [0.2] * dim}
                    for i in range(len(body["input"]))
                ]
            }
            raw = json.dumps(payload).encode("utf-8")
            resp = MagicMock()
            resp.read.return_value = raw
            resp.__enter__.return_value = resp
            resp.__exit__.return_value = False
            return resp

        def embed(texts):
            return voyage_embed_texts(
                texts,
                input_type="document",
                max_retries=3,
                sleep_fn=sleeps.append,
            )

        conn = _FakeConn([_chunk(1, 1, "retry this chunk")])
        with (
            patch.dict(os.environ, {"VOYAGE_API_KEY": "pa-reembed-retry"}, clear=False),
            patch("urllib.request.urlopen", side_effect=fake_urlopen),
        ):
            result = reembed_corpus(1, connection=conn, embed_fn=embed, page_size=128)

        self.assertEqual(result.written, 1)
        self.assertEqual(result.remaining, 0)
        self.assertEqual(calls["n"], 2)
        self.assertEqual(sleeps, [1.25])
        decoded = np.frombuffer(
            conn.chunks[0]["vector_full"][len(VECTOR_BLOB_MAGIC) :],
            dtype="<f4",
        )
        self.assertEqual(decoded.shape, (1024,))


if __name__ == "__main__":
    unittest.main()
