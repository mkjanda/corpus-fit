"""Tests for streaming heartbeats, Qwen timeouts, MariaDB reconnect, and batched projection."""

from __future__ import annotations

import json
import os
import queue
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from corpusfit import EMBEDDING_DIM, MANIFOLD_DIM  # noqa: E402
from corpusfit.app import (  # noqa: E402
    DEFAULT_STREAM_HEARTBEAT_SECONDS,
    _stream_ndjson_events,
    app,
    stream_heartbeat_seconds,
)
from corpusfit.autoencoder import Autoencoder  # noqa: E402
from corpusfit.fit import fit_corpus  # noqa: E402
from corpusfit.ingest import ensure_connection, ingest_markdown  # noqa: E402
from corpusfit.pipeline import BuildResult, _make_embed_fn  # noqa: E402
from corpusfit.qwen_chat import (  # noqa: E402
    DEFAULT_TIMEOUT_SECONDS as DEFAULT_CHAT_TIMEOUT_SECONDS,
    ChatError,
    chat_timeout_seconds,
    complete_chat,
    rewrite_from_passages,
)
from corpusfit.qwen_embed import (  # noqa: E402
    DEFAULT_TIMEOUT_SECONDS as DEFAULT_EMBED_TIMEOUT_SECONDS,
    EmbeddingError,
    embed_texts,
    embed_timeout_seconds,
)


class StreamHeartbeatTests(unittest.TestCase):
    def test_stream_heartbeat_seconds_parsing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with patch("corpusfit.envfile._REPO_ROOT", Path(tmp)):
                with patch.dict(os.environ, {}, clear=False):
                    os.environ.pop("CORPUSFIT_STREAM_HEARTBEAT_SECONDS", None)
                    self.assertEqual(
                        stream_heartbeat_seconds(),
                        DEFAULT_STREAM_HEARTBEAT_SECONDS,
                    )
                with patch.dict(
                    os.environ, {"CORPUSFIT_STREAM_HEARTBEAT_SECONDS": "0"}
                ):
                    self.assertEqual(stream_heartbeat_seconds(), 0.0)
                with patch.dict(
                    os.environ, {"CORPUSFIT_STREAM_HEARTBEAT_SECONDS": "5.5"}
                ):
                    self.assertEqual(stream_heartbeat_seconds(), 5.5)
                with patch.dict(
                    os.environ, {"CORPUSFIT_STREAM_HEARTBEAT_SECONDS": "-3"}
                ):
                    self.assertEqual(
                        stream_heartbeat_seconds(),
                        DEFAULT_STREAM_HEARTBEAT_SECONDS,
                    )
                with patch.dict(
                    os.environ, {"CORPUSFIT_STREAM_HEARTBEAT_SECONDS": "invalid"}
                ):
                    self.assertEqual(
                        stream_heartbeat_seconds(),
                        DEFAULT_STREAM_HEARTBEAT_SECONDS,
                    )

    def test_stream_ndjson_events_emits_heartbeats_without_message_while_idle(self) -> None:
        events: queue.Queue[dict | None] = queue.Queue()

        def producer() -> None:
            time.sleep(0.14)
            events.put({"type": "progress", "percent": 50, "message": "Halfway"})
            events.put({"type": "done", "percent": 100, "corpus_id": 7})
            events.put(None)

        thread = threading.Thread(target=producer, daemon=True)
        thread.start()
        lines = list(_stream_ndjson_events(events, heartbeat_interval_s=0.04))
        thread.join(timeout=2)

        parsed = [json.loads(line) for line in lines]
        heartbeats = [event for event in parsed if event.get("type") == "heartbeat"]
        self.assertGreaterEqual(len(heartbeats), 1)
        for hb in heartbeats:
            self.assertNotIn("message", hb)
            self.assertNotIn("percent", hb)
            self.assertIsInstance(hb.get("elapsed_ms"), int)
        self.assertEqual(parsed[-1]["type"], "done")
        self.assertEqual(parsed[-1]["corpus_id"], 7)

    def test_stream_ndjson_events_skips_heartbeats_when_disabled(self) -> None:
        events: queue.Queue[dict | None] = queue.Queue()
        events.put({"type": "done", "corpus_id": 1})
        events.put(None)
        parsed = [
            json.loads(line)
            for line in _stream_ndjson_events(events, heartbeat_interval_s=0)
        ]
        self.assertEqual([e["type"] for e in parsed], ["done"])

    def test_build_and_increment_endpoints_stream_heartbeats_and_disable_proxy_buffering(
        self,
    ) -> None:
        client = TestClient(app)

        def slow_build(*_args, **_kwargs) -> BuildResult:
            time.sleep(0.12)
            return BuildResult(
                corpus_id=99,
                document_count=1,
                chunk_count=3,
                page_count=1,
                reconstruction_loss=0.01,
                stub_embeddings=True,
                elapsed_ms=120,
            )

        with (
            patch.dict(os.environ, {"CORPUSFIT_STREAM_HEARTBEAT_SECONDS": "0.04"}),
            patch("corpusfit.app.build_collection", side_effect=slow_build),
            patch("corpusfit.app.increment_collection", side_effect=slow_build),
        ):
            build_res = client.post(
                "/collections/build",
                data={"session_id": "sess-1"},
                files=[("files", ("doc.md", b"# Doc\n\nHello.\n", "text/markdown"))],
            )
            self.assertEqual(build_res.status_code, 200)
            self.assertEqual(build_res.headers.get("x-accel-buffering"), "no")
            build_events = [
                json.loads(line)
                for line in build_res.text.splitlines()
                if line.strip()
            ]
            self.assertTrue(
                any(ev.get("type") == "heartbeat" for ev in build_events),
                f"expected heartbeat in {build_events}",
            )
            self.assertEqual(build_events[-1]["type"], "done")

            inc_res = client.post(
                "/collections/increment",
                data={"session_id": "sess-1", "corpus_id": "99"},
                files=[("files", ("more.md", b"# More\n\nText.\n", "text/markdown"))],
            )
            self.assertEqual(inc_res.status_code, 200)
            self.assertEqual(inc_res.headers.get("x-accel-buffering"), "no")
            inc_events = [
                json.loads(line)
                for line in inc_res.text.splitlines()
                if line.strip()
            ]
            self.assertTrue(
                any(ev.get("type") == "heartbeat" for ev in inc_events),
                f"expected heartbeat in {inc_events}",
            )
            self.assertEqual(inc_events[-1]["type"], "done")


class QwenTimeoutTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self._root = Path(self._tmp.name)
        self._patch = patch("corpusfit.envfile._REPO_ROOT", self._root)
        self._patch.start()

    def tearDown(self) -> None:
        self._patch.stop()
        self._tmp.cleanup()

    def test_embed_and_chat_timeout_env_parsing(self) -> None:
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("QWEN_EMBED_TIMEOUT_SECONDS", None)
            os.environ.pop("QWEN_CHAT_TIMEOUT_SECONDS", None)
            self.assertEqual(embed_timeout_seconds(), DEFAULT_EMBED_TIMEOUT_SECONDS)
            self.assertEqual(chat_timeout_seconds(), DEFAULT_CHAT_TIMEOUT_SECONDS)

        (self._root / ".env.local").write_text(
            "QWEN_EMBED_TIMEOUT_SECONDS=1200\nQWEN_CHAT_TIMEOUT_SECONDS=900\n",
            encoding="utf-8",
        )
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("QWEN_EMBED_TIMEOUT_SECONDS", None)
            os.environ.pop("QWEN_CHAT_TIMEOUT_SECONDS", None)
            self.assertEqual(embed_timeout_seconds(), 1200.0)
            self.assertEqual(chat_timeout_seconds(), 900.0)

        with patch.dict(
            os.environ,
            {
                "QWEN_EMBED_TIMEOUT_SECONDS": "0",
                "QWEN_CHAT_TIMEOUT_SECONDS": "none",
            },
        ):
            self.assertIsNone(embed_timeout_seconds())
            self.assertIsNone(chat_timeout_seconds())

        with patch.dict(
            os.environ,
            {
                "QWEN_EMBED_TIMEOUT_SECONDS": "-10",
                "QWEN_CHAT_TIMEOUT_SECONDS": "bad",
            },
        ):
            self.assertEqual(embed_timeout_seconds(), DEFAULT_EMBED_TIMEOUT_SECONDS)
            self.assertEqual(chat_timeout_seconds(), DEFAULT_CHAT_TIMEOUT_SECONDS)

    def test_embed_wraps_socket_timeout_error_cleanly(self) -> None:
        fake_opener = MagicMock()
        fake_opener.open.side_effect = TimeoutError("timed out")
        with patch("corpusfit.qwen_embed.urllib.request.build_opener", return_value=fake_opener):
            with self.assertRaises(EmbeddingError) as ctx:
                embed_texts(["hello"])
        self.assertIn("timed out", str(ctx.exception))

    def test_chat_wraps_socket_timeout_error_and_falls_back(self) -> None:
        fake_opener = MagicMock()
        fake_opener.open.side_effect = TimeoutError("read timed out")
        with patch("corpusfit.qwen_chat.urllib.request.build_opener", return_value=fake_opener):
            with self.assertRaises(ChatError) as ctx:
                complete_chat([{"role": "user", "content": "hi"}])
        self.assertIn("timed out", str(ctx.exception))

        with (
            patch("corpusfit.qwen_chat.qwen_reachable", return_value=True),
            patch("corpusfit.qwen_chat._listed_model_names", return_value={"qwen3:14b"}),
            patch("corpusfit.qwen_chat.urllib.request.build_opener", return_value=fake_opener),
        ):
            result = rewrite_from_passages(
                "What happened?", [{"chunk_id": 1, "body": "Passage body."}]
            )
        self.assertFalse(result["rewrite_used"])
        self.assertIn("timed out", result["rewrite_fallback"] or "")

    def test_embed_texts_reports_batch_progress(self) -> None:
        calls: list[tuple[int, int]] = []

        def fake_batch(items):
            return [[0.0] * EMBEDDING_DIM for _ in items]

        with patch("corpusfit.qwen_embed._embed_batch", side_effect=fake_batch):
            vectors = embed_texts(
                [f"chunk {i}" for i in range(20)],
                on_batch=lambda done, total: calls.append((done, total)),
            )
        self.assertEqual(len(vectors), 20)
        self.assertEqual(calls, [(8, 20), (16, 20), (20, 20)])


class EmbeddingProgressMilestoneTests(unittest.TestCase):
    def test_emits_bounded_milestones_for_large_documents_and_stays_quiet_for_small_ones(
        self,
    ) -> None:
        small_events: list[dict] = []
        with patch(
            "corpusfit.pipeline.pipeline_embed_texts",
            side_effect=lambda texts, on_batch=None: (
                [on_batch(i, len(texts)) for i in (8, len(texts))] if on_batch else None,
                ([[0.0] * EMBEDDING_DIM for _ in texts], True),
            )[1],
        ):
            fn_small = _make_embed_fn("small.md", 1, 1, small_events.append)
            fn_small([f"c{i}" for i in range(16)])
        self.assertEqual(small_events, [])

        large_events: list[dict] = []

        def fake_large_embed(texts, on_batch=None):
            total = len(texts)
            if on_batch is not None:
                for done in range(8, total + 1, 8):
                    on_batch(min(done, total), total)
            return [[0.0] * EMBEDDING_DIM for _ in texts], False

        with patch("corpusfit.pipeline.pipeline_embed_texts", side_effect=fake_large_embed):
            fn_large = _make_embed_fn("huge.md", 1, 1, large_events.append)
            fn_large([f"c{i}" for i in range(160)])
        self.assertGreaterEqual(len(large_events), 5)
        self.assertLessEqual(len(large_events), 10)
        self.assertTrue(all(ev["type"] == "progress" for ev in large_events))
        self.assertTrue(all("Embedding huge.md:" in ev["message"] for ev in large_events))


class DatabaseReconnectTests(unittest.TestCase):
    def test_ensure_connection_keeps_healthy_connection(self) -> None:
        conn = MagicMock()
        self.assertIs(ensure_connection(conn), conn)
        conn.ping.assert_called_once_with(reconnect=True)

    def test_ensure_connection_reconnects_when_ping_fails(self) -> None:
        stale = MagicMock()
        stale.ping.side_effect = RuntimeError("MySQL server has gone away")
        fresh = MagicMock()
        with patch("corpusfit.ingest.connect", return_value=fresh) as connect_mock:
            active = ensure_connection(stale)
        self.assertIs(active, fresh)
        connect_mock.assert_called_once()
        stale.close.assert_called_once()

    def test_ingest_markdown_recovers_when_connection_drops_during_embedding(self) -> None:
        stale = MagicMock()
        stale.ping.side_effect = RuntimeError("Lost connection to server")
        fresh_cursor = MagicMock()
        fresh_cursor.lastrowid = 5
        fresh = MagicMock()
        fresh.cursor.return_value.__enter__.return_value = fresh_cursor
        fresh.cursor.return_value.__exit__.return_value = False

        with patch("corpusfit.ingest.connect", return_value=fresh):
            result = ingest_markdown(
                "# Title\n\nSome text.\n",
                "big.md",
                connection=stale,
                embed_fn=lambda items: [[0.0] * EMBEDDING_DIM for _ in items],
            )
        self.assertEqual(result.chunk_count, 1)
        fresh.commit.assert_called_once()
        fresh.close.assert_called_once()

    def test_fit_corpus_recovers_when_connection_drops_during_training(self) -> None:
        rng = np.random.default_rng(7)
        vecs = rng.normal(size=(4, EMBEDDING_DIM))
        rows = [(i + 1, json.dumps(row.tolist())) for i, row in enumerate(vecs)]

        stale_cursor = MagicMock()
        stale_cursor.fetchall.return_value = rows
        stale = MagicMock()
        stale.cursor.return_value.__enter__.return_value = stale_cursor
        stale.cursor.return_value.__exit__.return_value = False
        stale.ping.side_effect = RuntimeError("MySQL server has gone away")

        fresh_cursor = MagicMock()
        fresh = MagicMock()
        fresh.cursor.return_value.__enter__.return_value = fresh_cursor
        fresh.cursor.return_value.__exit__.return_value = False

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("corpusfit.ingest.connect", return_value=fresh),
        ):
            result = fit_corpus(
                10,
                connection=stale,
                epochs=2,
                batch_size=4,
                encoder_root=Path(tmp),
            )
        self.assertEqual(result.chunk_count, 4)
        fresh.commit.assert_called_once()
        fresh.close.assert_called_once()
        update_calls = [
            call
            for call in fresh_cursor.execute.call_args_list
            if str(call.args[0]).startswith("UPDATE chunks SET vector_256")
        ]
        self.assertEqual(len(update_calls), 4)


class BatchedEncodeTests(unittest.TestCase):
    def test_batched_encode_matches_single_batch_output(self) -> None:
        rng = np.random.default_rng(42)
        matrix = rng.normal(size=(11, EMBEDDING_DIM))
        model = Autoencoder(rng=np.random.default_rng(0), device="cpu")
        full = model.encode(matrix, batch_size=64)
        batched = model.encode(matrix, batch_size=3)
        self.assertEqual(batched.shape, (11, MANIFOLD_DIM))
        np.testing.assert_allclose(batched, full, rtol=1e-12, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
