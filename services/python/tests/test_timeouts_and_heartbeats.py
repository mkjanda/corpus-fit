"""Tests for streaming heartbeats, Qwen timeouts, MariaDB reconnect, and batched projection."""

from __future__ import annotations

import json
import os
import queue
import random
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
from corpusfit.embed import embed_texts as stub_embed_texts  # noqa: E402
from corpusfit.fit import fit_corpus  # noqa: E402
from corpusfit.ingest import ensure_connection, ingest_markdown  # noqa: E402
from corpusfit.pipeline import BuildResult, _make_embed_fn, build_collection  # noqa: E402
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
    embed_batch_size,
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

    def test_embed_texts_reports_batch_and_per_chunk_progress(self) -> None:
        batch_calls: list[tuple[int, int]] = []
        chunk_calls: list[tuple[int, int]] = []

        def fake_batch(items, on_single=None):
            return [[0.0] * EMBEDDING_DIM for _ in items]

        with patch("corpusfit.qwen_embed._embed_batch", side_effect=fake_batch):
            vectors = embed_texts(
                [f"chunk {i}" for i in range(20)],
                on_batch=lambda done, total: batch_calls.append((done, total)),
                on_chunk=lambda done, total: chunk_calls.append((done, total)),
            )
        self.assertEqual(len(vectors), 20)
        self.assertEqual(batch_calls, [(8, 20), (16, 20), (20, 20)])
        self.assertEqual(chunk_calls, [(i, 20) for i in range(1, 21)])

    def test_embed_batch_size_env_parsing(self) -> None:
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("QWEN_EMBED_BATCH_SIZE", None)
            self.assertEqual(embed_batch_size(), 8)
        with patch.dict(os.environ, {"QWEN_EMBED_BATCH_SIZE": "1"}):
            self.assertEqual(embed_batch_size(), 1)
        with patch.dict(os.environ, {"QWEN_EMBED_BATCH_SIZE": "0"}):
            self.assertEqual(embed_batch_size(), 1)
        with patch.dict(os.environ, {"QWEN_EMBED_BATCH_SIZE": "bad"}):
            self.assertEqual(embed_batch_size(), 8)


class PerChunkEmbeddingProgressTests(unittest.TestCase):
    def test_stub_embed_texts_reports_each_chunk(self) -> None:
        ticks: list[tuple[int, int]] = []
        with patch("corpusfit.embed.voyage_configured", return_value=False):
            matrix, stub = stub_embed_texts(
                ["a", "b", "c", "d"],
                on_chunk=lambda done, total: ticks.append((done, total)),
            )
        self.assertTrue(stub)
        self.assertEqual(matrix.shape, (4, EMBEDDING_DIM))
        self.assertEqual(ticks, [(1, 4), (2, 4), (3, 4), (4, 4)])

    def test_make_embed_fn_emits_structured_per_chunk_events_without_log_messages(
        self,
    ) -> None:
        events: list[dict] = []

        def fake_pipeline_embed(texts, on_batch=None, on_chunk=None):
            total = len(texts)
            if on_chunk is not None:
                for idx in range(1, total + 1):
                    on_chunk(idx, total)
            return [[0.0] * EMBEDDING_DIM for _ in texts], True

        with patch("corpusfit.pipeline.pipeline_embed_texts", side_effect=fake_pipeline_embed):
            first = _make_embed_fn("part1.md", 0, 10, events.append)
            first([f"c{i}" for i in range(4)])
            second = _make_embed_fn("part2.md", 4, 10, events.append)
            second([f"c{i}" for i in range(6)])

        self.assertEqual(len(events), 10)
        self.assertEqual([ev["completed"] for ev in events], list(range(1, 11)))
        self.assertTrue(all(ev["type"] == "progress" for ev in events))
        self.assertTrue(all(ev["stage"] == "embedding" for ev in events))
        self.assertTrue(all(ev["total"] == 10 for ev in events))
        self.assertTrue(all("message" not in ev for ev in events))
        self.assertEqual(events[0]["filename"], "part1.md")
        self.assertEqual(events[-1]["filename"], "part2.md")

    def test_build_collection_streams_per_chunk_embedding_events(self) -> None:
        cursor = MagicMock()
        cursor.lastrowid = 1
        conn = MagicMock()
        conn.cursor.return_value.__enter__.return_value = cursor
        conn.cursor.return_value.__exit__.return_value = False
        events: list[dict] = []

        with tempfile.TemporaryDirectory() as tmp:
            doc = Path(tmp) / "guide.md"
            # ~400 words with narrative preset (128 tokens, 32 overlap) -> multiple chunks.
            doc.write_text(
                "# Guide\n\n" + " ".join(f"word{i}" for i in range(400)) + "\n",
                encoding="utf-8",
            )
            with (
                patch("corpusfit.pipeline.connect", return_value=conn),
                patch("corpusfit.pipeline.ensure_document_page_count"),
                patch("corpusfit.embed.voyage_configured", return_value=False),
                patch("corpusfit.pipeline.qwen_reachable", return_value=False),
                patch("corpusfit.ingest.qwen_reachable", return_value=False),
                patch("corpusfit.pipeline.fit_corpus") as fit_mock,
            ):
                fit_mock.return_value = type(
                    "Fit", (), {"chunk_count": 5, "reconstruction_loss": 0.01}
                )()
                result = build_collection(
                    [doc],
                    session_id="sess-embed",
                    document_types=["narrative"],
                    on_progress=events.append,
                )

        embed_events = [
            ev
            for ev in events
            if ev.get("type") == "progress" and ev.get("stage") == "embedding"
        ]
        self.assertGreater(result.chunk_count, 1)
        # First event starts immediately at completed=0 with estimated=True.
        self.assertEqual(embed_events[0]["completed"], 0)
        self.assertTrue(embed_events[0]["estimated"])
        self.assertGreater(embed_events[0]["total"], 1)
        # Final event locks onto exact total with estimated=False.
        self.assertFalse(embed_events[-1]["estimated"])
        self.assertEqual(embed_events[-1]["completed"], embed_events[-1]["total"])
        actual_total = embed_events[-1]["total"]
        self.assertGreater(actual_total, 1)
        # Completed counts advance monotonically from 0 through actual_total, ending on exact finish.
        streaming_counts = [ev["completed"] for ev in embed_events[:-1]]
        self.assertEqual(streaming_counts, list(range(0, actual_total + 1)))
        self.assertTrue(all(ev["estimated"] is True for ev in embed_events[:-1]))
        self.assertTrue(all("message" not in ev for ev in embed_events))

    def test_build_collection_converts_tab_once_bumps_low_estimate_and_emits_truncation_log(
        self,
    ) -> None:
        from corpusfit.convert import convert_file as real_convert_file

        cursor = MagicMock()
        cursor.lastrowid = 1
        conn = MagicMock()
        conn.cursor.return_value.__enter__.return_value = cursor
        conn.cursor.return_value.__exit__.return_value = False
        events: list[dict] = []

        with tempfile.TemporaryDirectory() as tmp:
            tab = Path(tmp) / "entries.tab"
            # Dense 1-char tokens separated by tabs so actual chunks exceed the char/4 estimate.
            rng = random.Random(7)
            rows = ["k\tv"] + [
                f"{i}\t" + " ".join(rng.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(40))
                for i in range(40)
            ]
            tab.write_text("\n".join(rows) + "\n", encoding="utf-8")

            convert_calls = 0

            def counting_convert(path):
                nonlocal convert_calls
                convert_calls += 1
                return real_convert_file(path)

            with (
                patch.dict(os.environ, {"CORPUSFIT_DOCUMENT_MARKDOWN_MAX_BYTES": "512"}),
                patch("corpusfit.convert.convert_file", side_effect=counting_convert),
                patch("corpusfit.pipeline.connect", return_value=conn),
                patch("corpusfit.pipeline.ensure_document_page_count"),
                patch("corpusfit.embed.voyage_configured", return_value=False),
                patch("corpusfit.pipeline.qwen_reachable", return_value=False),
                patch("corpusfit.ingest.qwen_reachable", return_value=False),
                patch("corpusfit.pipeline.fit_corpus") as fit_mock,
            ):
                fit_mock.return_value = type(
                    "Fit", (), {"chunk_count": 10, "reconstruction_loss": 0.01}
                )()
                build_collection(
                    [tab],
                    session_id="sess-tab",
                    document_types=["narrative"],
                    on_progress=events.append,
                )

        # Converted exactly once across measure_files + streaming ingest.
        self.assertEqual(convert_calls, 1)

        embed_events = [
            ev
            for ev in events
            if ev.get("type") == "progress" and ev.get("stage") == "embedding"
        ]
        self.assertTrue(embed_events[0]["estimated"])
        self.assertFalse(embed_events[-1]["estimated"])
        self.assertEqual(embed_events[-1]["completed"], embed_events[-1]["total"])
        # Estimate bumped smoothly when completed passed the initial estimate.
        totals_while_estimated = [ev["total"] for ev in embed_events[:-1]]
        self.assertGreater(max(totals_while_estimated), totals_while_estimated[0])
        for ev in embed_events:
            self.assertLessEqual(ev["completed"], ev["total"])

        # Oversized documents.markdown logged an INFO event to the Developer Log stream.
        self.assertTrue(
            any(
                ev.get("level") == "info"
                and "truncated documents.markdown preview" in str(ev.get("message") or "")
                for ev in events
            )
        )

    def test_increment_collection_emits_estimated_then_exact_embedding_progress(self) -> None:
        from corpusfit.pipeline import increment_collection
        from corpusfit.project import encoder_path

        cursor = MagicMock()
        cursor.lastrowid = 1
        conn = MagicMock()
        conn.cursor.return_value.__enter__.return_value = cursor
        conn.cursor.return_value.__exit__.return_value = False
        events: list[dict] = []

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            encoder_path(root, "12").write_bytes(b"encoder")
            doc = root / "added.md"
            doc.write_text(
                "# Added\n\n" + " ".join(f"item{i}" for i in range(300)) + "\n",
                encoding="utf-8",
            )
            with (
                patch("corpusfit.pipeline.connect", return_value=conn),
                patch("corpusfit.pipeline.encoder_dir", return_value=root),
                patch("corpusfit.pipeline.corpus_session_id", return_value="sess-inc"),
                patch("corpusfit.pipeline.corpus_stored_page_count", return_value=1),
                patch("corpusfit.pipeline.corpus_document_count", return_value=1),
                patch("corpusfit.pipeline.ensure_document_page_count"),
                patch("corpusfit.embed.voyage_configured", return_value=False),
                patch("corpusfit.pipeline.qwen_reachable", return_value=False),
                patch("corpusfit.ingest.qwen_reachable", return_value=False),
                patch("corpusfit.pipeline.fine_tune_corpus") as ft_mock,
            ):
                ft_mock.return_value = type(
                    "Fit",
                    (),
                    {
                        "chunk_count": 6,
                        "reconstruction_loss": 0.02,
                        "encoder_changed": True,
                    },
                )()
                increment_collection(
                    [doc],
                    corpus_id=12,
                    session_id="sess-inc",
                    document_types=["narrative"],
                    on_progress=events.append,
                )

        embed_events = [
            ev
            for ev in events
            if ev.get("type") == "progress" and ev.get("stage") == "embedding"
        ]
        self.assertGreaterEqual(len(embed_events), 3)
        self.assertEqual(embed_events[0]["completed"], 0)
        self.assertTrue(embed_events[0]["estimated"])
        self.assertFalse(embed_events[-1]["estimated"])
        self.assertEqual(embed_events[-1]["completed"], embed_events[-1]["total"])

    def test_ingest_markdown_streams_chunks_lazily_without_full_pre_materialization(
        self,
    ) -> None:
        from corpusfit.chunk import MarkdownChunk

        cursor = MagicMock()
        cursor.lastrowid = 1
        conn = MagicMock()
        conn.cursor.return_value.__enter__.return_value = cursor
        conn.cursor.return_value.__exit__.return_value = False

        yielded = 0
        yielded_at_embed: list[int] = []

        def lazy_chunks():
            nonlocal yielded
            for idx in range(6):
                yielded += 1
                yield MarkdownChunk(
                    body=f"chunk {idx}",
                    start_char=idx * 8,
                    end_char=(idx + 1) * 8,
                    index=idx,
                    token_count=2,
                )

        def fake_embed(items):
            yielded_at_embed.append(yielded)
            return [[0.0] * EMBEDDING_DIM for _ in items]

        result = ingest_markdown(
            "chunk 0 chunk 1 chunk 2 chunk 3 chunk 4 chunk 5",
            "lazy.md",
            connection=conn,
            embed_fn=fake_embed,
            precomputed_chunks=lazy_chunks(),
            persist_batch_size=2,
        )
        self.assertEqual(result.chunk_count, 6)
        # Each embed batch only pulled 2 chunks from the generator so far (2, 4, 6), never 6 upfront.
        self.assertEqual(yielded_at_embed, [2, 4, 6])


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
        # Header commit + incremental chunk batch commit.
        self.assertGreaterEqual(fresh.commit.call_count, 2)
        fresh.close.assert_called_once()

    def test_ingest_markdown_persists_chunks_incrementally_per_batch(self) -> None:
        events: list[str] = []
        cursor = MagicMock()
        cursor.lastrowid = 10

        def record_execute(sql, params=None):
            if str(sql).startswith("INSERT INTO chunks"):
                events.append("insert-chunk")
            elif str(sql).startswith("INSERT INTO documents"):
                events.append("insert-doc")

        cursor.execute.side_effect = record_execute
        conn = MagicMock()
        conn.cursor.return_value.__enter__.return_value = cursor
        conn.cursor.return_value.__exit__.return_value = False
        conn.commit.side_effect = lambda: events.append("commit")

        def fake_embed(items):
            events.append(f"embed-{len(items)}")
            return [[0.0] * EMBEDDING_DIM for _ in items]

        # 5 chunks with persist_batch_size=2 -> 3 batches (2, 2, 1)
        text = " ".join(f"word{i}" for i in range(500))
        result = ingest_markdown(
            text,
            "streamed.md",
            document_type="narrative",
            connection=conn,
            embed_fn=fake_embed,
            persist_batch_size=2,
        )
        self.assertGreaterEqual(result.chunk_count, 4)
        # Header commits before the first embed, and each embedded batch commits before the next embed.
        first_embed_idx = next(i for i, e in enumerate(events) if e.startswith("embed-"))
        self.assertIn("insert-doc", events[:first_embed_idx])
        self.assertIn("commit", events[:first_embed_idx])
        second_embed_idx = next(
            i for i, e in enumerate(events[first_embed_idx + 1 :], start=first_embed_idx + 1)
            if e.startswith("embed-")
        )
        self.assertIn("insert-chunk", events[first_embed_idx:second_embed_idx])
        self.assertIn("commit", events[first_embed_idx:second_embed_idx])

    def test_ingest_markdown_keeps_committed_batches_on_mid_run_error_and_cleans_up_zero_chunk_error(
        self,
    ) -> None:
        text = " ".join(f"token{i}" for i in range(500))

        # Case 1: fails on batch 2 -> batch 1 stays durably committed (no DELETE).
        cursor_mid = MagicMock()
        cursor_mid.lastrowid = 1
        conn_mid = MagicMock()
        conn_mid.cursor.return_value.__enter__.return_value = cursor_mid
        conn_mid.cursor.return_value.__exit__.return_value = False
        batch_num = 0

        def fail_second_batch(items):
            nonlocal batch_num
            batch_num += 1
            if batch_num == 2:
                raise EmbeddingError("Ollama crashed mid-run")
            return [[0.0] * EMBEDDING_DIM for _ in items]

        with self.assertRaises(EmbeddingError):
            ingest_markdown(
                text,
                "midfail.md",
                document_type="narrative",
                connection=conn_mid,
                embed_fn=fail_second_batch,
                persist_batch_size=2,
            )
        executed_mid = [str(c.args[0]) for c in cursor_mid.execute.call_args_list]
        self.assertEqual(
            sum(1 for sql in executed_mid if sql.startswith("INSERT INTO chunks")),
            2,
        )
        self.assertFalse(any(sql.startswith("DELETE FROM documents") for sql in executed_mid))

        # Case 2: fails on batch 1 (0 chunks persisted) -> cleans up empty document/corpus shell.
        cursor_zero = MagicMock()
        cursor_zero.lastrowid = 5
        conn_zero = MagicMock()
        conn_zero.cursor.return_value.__enter__.return_value = cursor_zero
        conn_zero.cursor.return_value.__exit__.return_value = False

        with self.assertRaises(EmbeddingError):
            ingest_markdown(
                text,
                "zerofail.md",
                document_type="narrative",
                connection=conn_zero,
                embed_fn=lambda _items: (_ for _ in ()).throw(
                    EmbeddingError("Ollama down")
                ),
                persist_batch_size=2,
            )
        executed_zero = [str(c.args[0]) for c in cursor_zero.execute.call_args_list]
        self.assertTrue(any(sql.startswith("DELETE FROM documents") for sql in executed_zero))
        self.assertTrue(any(sql.startswith("DELETE FROM corpus") for sql in executed_zero))

    def test_ingest_markdown_reconnects_between_embedding_batches(self) -> None:
        first_cursor = MagicMock()
        first_cursor.lastrowid = 7
        first_conn = MagicMock()
        first_conn.cursor.return_value.__enter__.return_value = first_cursor
        first_conn.cursor.return_value.__exit__.return_value = False

        ping_calls = 0

        def drop_on_second_batch(*_args, **_kwargs):
            nonlocal ping_calls
            ping_calls += 1
            # Header ping (1) + batch-1 ping (2) succeed; batch-2 ping (3) drops.
            if ping_calls >= 3:
                raise RuntimeError("MySQL server has gone away")

        first_conn.ping.side_effect = drop_on_second_batch

        fresh_cursor = MagicMock()
        fresh_conn = MagicMock()
        fresh_conn.cursor.return_value.__enter__.return_value = fresh_cursor
        fresh_conn.cursor.return_value.__exit__.return_value = False

        text = " ".join(f"alpha{i}" for i in range(500))
        with patch("corpusfit.ingest.connect", return_value=fresh_conn):
            result = ingest_markdown(
                text,
                "reconnect.md",
                document_type="narrative",
                connection=first_conn,
                embed_fn=lambda items: [[0.0] * EMBEDDING_DIM for _ in items],
                persist_batch_size=2,
            )

        self.assertGreaterEqual(result.chunk_count, 4)
        first_inserts = sum(
            1
            for c in first_cursor.execute.call_args_list
            if str(c.args[0]).startswith("INSERT INTO chunks")
        )
        fresh_inserts = sum(
            1
            for c in fresh_cursor.execute.call_args_list
            if str(c.args[0]).startswith("INSERT INTO chunks")
        )
        self.assertEqual(first_inserts, 2)
        self.assertEqual(first_inserts + fresh_inserts, result.chunk_count)
        fresh_conn.close.assert_called_once()

    def test_write_vector_256_commits_periodically_on_large_batches(self) -> None:
        from corpusfit.fit import write_vector_256

        cursor = MagicMock()
        conn = MagicMock()
        conn.cursor.return_value.__enter__.return_value = cursor
        conn.cursor.return_value.__exit__.return_value = False
        projected = np.zeros((5, MANIFOLD_DIM), dtype=np.float64)

        write_vector_256(conn, [1, 2, 3, 4, 5], projected, commit_every=2)
        # Batches [1,2] and [3,4] trigger intermediate commits; caller commits final batch [5].
        self.assertEqual(conn.commit.call_count, 2)
        self.assertEqual(cursor.executemany.call_count, 3)
        self.assertEqual(
            [len(call.args[1]) for call in cursor.executemany.call_args_list],
            [2, 2, 1],
        )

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
                encoder_root=Path(tmp),
            )
        self.assertEqual(result.chunk_count, 4)
        fresh.commit.assert_called_once()
        fresh.close.assert_called_once()
        update_rows = [
            row
            for call in fresh_cursor.executemany.call_args_list
            if str(call.args[0]).startswith("UPDATE chunks SET vector_256")
            for row in call.args[1]
        ]
        self.assertEqual(len(update_rows), 4)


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
