"""Tests for embedding job cancellation and the per-user job lock."""

from __future__ import annotations

import http.client
import json
import os
import socket
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import uvicorn
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from corpusfit import EMBEDDING_DIM  # noqa: E402
from corpusfit.app import CLIENT_IP_HEADER, app  # noqa: E402
from corpusfit.chunk import MarkdownChunk  # noqa: E402
from corpusfit.ingest import IngestError, IngestResult, ingest_markdown  # noqa: E402
from corpusfit.jobs import (  # noqa: E402
    JOB_IN_PROGRESS_MESSAGE,
    CancelToken,
    JobCancelled,
    JobRegistry,
    check_cancelled,
    client_ip_key,
    job_registry,
    use_cancel_token,
)
from corpusfit.pipeline import BuildResult, build_collection, increment_collection  # noqa: E402
from corpusfit.project import encoder_path  # noqa: E402
from corpusfit.voyage_embed import embed_texts as voyage_embed_texts  # noqa: E402

FILES = [("files", ("doc.md", b"# Doc\n\nHello.\n", "text/markdown"))]


def _result(corpus_id: int = 42) -> BuildResult:
    return BuildResult(
        corpus_id=corpus_id,
        document_count=1,
        chunk_count=3,
        page_count=1,
        reconstruction_loss=0.01,
        stub_embeddings=True,
        elapsed_ms=1,
    )


def _wait_for(predicate, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return predicate()


class JobRegistryTests(unittest.TestCase):
    def test_one_job_per_session_and_per_ip(self) -> None:
        registry = JobRegistry(lease_seconds=30)
        job = registry.acquire("s1", "203.0.113.5")
        self.assertIsNotNone(job)
        self.assertIsNone(registry.acquire("s1", "198.51.100.1"))
        self.assertIsNone(registry.acquire("incognito", "203.0.113.5"))
        self.assertIsNone(registry.acquire("incognito", "::ffff:203.0.113.5"))
        other = registry.acquire("s2", "198.51.100.1")
        self.assertIsNotNone(other)
        registry.release(job)
        self.assertIsNotNone(registry.acquire("incognito", "203.0.113.5"))

    def test_ipv6_shares_a_lock_per_64(self) -> None:
        self.assertEqual(client_ip_key("2001:db8:1:2::1"), client_ip_key("2001:db8:1:2:ffff::9"))
        self.assertNotEqual(client_ip_key("2001:db8:1:2::1"), client_ip_key("2001:db8:1:3::1"))
        self.assertIsNone(client_ip_key("not-an-ip"))

    def test_expired_lease_is_replaced_and_stale_job_cancelled(self) -> None:
        now = [0.0]
        registry = JobRegistry(lease_seconds=10, clock=lambda: now[0])
        stale = registry.acquire("s1", "203.0.113.5")
        now[0] = 8
        self.assertTrue(registry.renew(stale))
        now[0] = 15
        self.assertIsNone(registry.acquire("s1"))
        now[0] = 19
        fresh = registry.acquire("s1")
        self.assertIsNotNone(fresh)
        self.assertTrue(stale.token.cancelled)
        self.assertFalse(registry.renew(stale))
        registry.release(stale)
        self.assertIsNone(registry.acquire("s1"))
        self.assertIsNotNone(registry.acquire("s2", "203.0.113.5"))

    def test_renewal_releases_lock_when_worker_dies(self) -> None:
        registry = JobRegistry(lease_seconds=0.2)
        job = registry.acquire("s1")
        worker = threading.Thread(target=lambda: None)
        worker.start()
        worker.join()
        registry.start_renewal(job, worker)
        self.assertTrue(_wait_for(job.finished.is_set))
        self.assertIsNotNone(registry.acquire("s1"))

    def test_grace_period_delays_cancel(self) -> None:
        registry = JobRegistry(lease_seconds=30)
        job = registry.acquire("s1")
        job.schedule_cancel(0.1)
        self.assertFalse(job.token.cancelled)
        self.assertTrue(_wait_for(lambda: job.token.cancelled))
        registry.release(job)


class CancellationTests(unittest.TestCase):
    def test_voyage_stops_before_next_batch(self) -> None:
        token = CancelToken()
        calls: list[int] = []

        def fake_urlopen(req, **_kwargs):
            inputs = json.loads(req.data)["input"]
            calls.append(len(inputs))
            token.cancel()
            payload = {"data": [{"index": i, "embedding": [0.1] * 1024} for i in range(len(inputs))]}
            response = MagicMock()
            response.read.return_value = json.dumps(payload).encode()
            response.__enter__.return_value = response
            response.__exit__.return_value = False
            return response

        with (
            patch.dict(os.environ, {"VOYAGE_API_KEY": "pa-cancel"}),
            patch("urllib.request.urlopen", side_effect=fake_urlopen),
            use_cancel_token(token),
        ):
            with self.assertRaises(JobCancelled):
                voyage_embed_texts(
                    [f"text {i}" for i in range(6)],
                    model="voyage-4-large",
                    output_dimension=1024,
                    batch_size=2,
                )
        self.assertEqual(calls, [2])

    def test_cancelled_ingest_discards_partial_document(self) -> None:
        cursor = MagicMock()
        cursor.lastrowid = 7
        conn = MagicMock()
        conn.cursor.return_value.__enter__.return_value = cursor
        conn.cursor.return_value.__exit__.return_value = False
        conn.corpusfit_paramstyle = "format"
        token = CancelToken()
        chunks = [
            MarkdownChunk(body=f"chunk {i}", start_char=i, end_char=i + 1, index=i, token_count=2)
            for i in range(4)
        ]
        batches: list[int] = []

        def embed(items):
            batches.append(len(items))
            token.cancel()
            return [[0.0] * EMBEDDING_DIM for _ in items]

        with use_cancel_token(token), self.assertRaises(JobCancelled):
            ingest_markdown(
                "text",
                "doc.md",
                connection=conn,
                session_id="s1",
                embed_fn=embed,
                precomputed_chunks=chunks,
                persist_batch_size=2,
            )
        self.assertEqual(batches, [2])
        statements = [str(call.args[0]) for call in cursor.execute.call_args_list]
        self.assertTrue(any(sql.startswith("DELETE FROM documents") for sql in statements))
        self.assertTrue(any(sql.startswith("DELETE FROM corpus") for sql in statements))

    def _pipeline_patches(self, root: Path, token: CancelToken):
        count = SimpleNamespace(filename="a.md", pages=1, detail="1 page", markdown="# A\n\nText.")
        ingested: list[str] = []

        def ingest(_markdown, filename, **kwargs):
            ingested.append(filename)
            token.cancel()
            return IngestResult(
                corpus_id=kwargs.get("corpus_id") or 12,
                document_id=100 + len(ingested),
                filename=filename,
                chunk_count=2,
            )

        conn = MagicMock()
        patches = [
            patch("corpusfit.pipeline.connect", return_value=conn),
            patch("corpusfit.pipeline.ensure_connection", side_effect=lambda c: c),
            patch("corpusfit.pipeline.ensure_document_page_count"),
            patch("corpusfit.pipeline.ensure_chunks_vector_full"),
            patch("corpusfit.pipeline.encoder_dir", return_value=root),
            patch(
                "corpusfit.pipeline.measure_files",
                return_value=([count, SimpleNamespace(**{**vars(count), "markdown": "# B\n\nOther."})], 2),
            ),
            patch("corpusfit.pipeline.ingest_markdown", side_effect=ingest),
            patch("corpusfit.pipeline.corpus_session_id", return_value="s1"),
            patch("corpusfit.pipeline.corpus_stored_page_count", return_value=1),
            patch("corpusfit.pipeline.corpus_document_count", return_value=1),
            patch.dict(os.environ, {"CORPUSFIT_EMBED_PROVIDER": "stub"}),
        ]
        return conn, ingested, patches

    def test_cancelled_build_deletes_partial_corpus(self) -> None:
        from contextlib import ExitStack

        token = CancelToken()
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            root = Path(tmp)
            conn, ingested, patches = self._pipeline_patches(root, token)
            for item in patches:
                stack.enter_context(item)
            delete = stack.enter_context(patch("corpusfit.pipeline.delete_session_corpus"))
            fit = stack.enter_context(patch("corpusfit.pipeline.fit_corpus"))
            stack.enter_context(use_cancel_token(token))
            with self.assertRaises(JobCancelled):
                build_collection([root / "a.md", root / "b.md"], session_id="s1")
            self.assertEqual(ingested, ["a.md"])
            delete.assert_called_once_with(conn, 12, session_id="s1", encoder_dir=root)
            fit.assert_not_called()

    def test_cancelled_increment_removes_only_new_documents(self) -> None:
        from contextlib import ExitStack

        token = CancelToken()
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            root = Path(tmp)
            encoder_path(root, "12").write_bytes(b"encoder")
            conn, ingested, patches = self._pipeline_patches(root, token)
            for item in patches:
                stack.enter_context(item)
            delete = stack.enter_context(patch("corpusfit.pipeline.delete_documents"))
            drop = stack.enter_context(patch("corpusfit.pipeline.delete_session_corpus"))
            fit = stack.enter_context(patch("corpusfit.pipeline.fine_tune_corpus"))
            stack.enter_context(use_cancel_token(token))
            with self.assertRaises(JobCancelled):
                increment_collection([root / "a.md", root / "b.md"], corpus_id=12, session_id="s1")
            self.assertEqual(ingested, ["a.md"])
            delete.assert_called_once_with(conn, 12, [101])
            drop.assert_not_called()
            fit.assert_not_called()


class EndpointLockTests(unittest.TestCase):
    def setUp(self) -> None:
        self.client = TestClient(app, client=("127.0.0.1", 50000))

    def tearDown(self) -> None:
        self.assertTrue(_wait_for(lambda: job_registry.active_count() == 0))

    def test_rejects_second_job_for_same_session_or_ip(self) -> None:
        holder = job_registry.acquire("s1", "203.0.113.9")
        try:
            with patch("corpusfit.app.build_collection", return_value=_result()):
                same_session = self.client.post("/collections/build", data={"session_id": "s1"}, files=FILES)
                same_ip = self.client.post(
                    "/collections/increment",
                    data={"session_id": "incognito", "corpus_id": "12"},
                    files=FILES,
                    headers={CLIENT_IP_HEADER: "203.0.113.9"},
                )
                other = self.client.post(
                    "/collections/build",
                    data={"session_id": "s2"},
                    files=FILES,
                    headers={CLIENT_IP_HEADER: "198.51.100.7"},
                )
        finally:
            job_registry.release(holder)
        self.assertEqual(same_session.status_code, 409)
        self.assertEqual(same_session.json()["detail"], JOB_IN_PROGRESS_MESSAGE)
        self.assertEqual(same_ip.status_code, 409)
        self.assertEqual(other.status_code, 200)

    def test_client_ip_header_ignored_from_remote_peer(self) -> None:
        remote = TestClient(app, client=("198.51.100.20", 50000))
        holder = job_registry.acquire("s1", "198.51.100.20")
        try:
            response = remote.post(
                "/collections/build",
                data={"session_id": "s2"},
                files=FILES,
                headers={CLIENT_IP_HEADER: "203.0.113.1"},
            )
        finally:
            job_registry.release(holder)
        self.assertEqual(response.status_code, 409)

    def test_lock_released_after_success_and_failure(self) -> None:
        for outcome in (_result(), IngestError("boom"), RuntimeError("crash")):
            kwargs = {"side_effect": outcome} if isinstance(outcome, Exception) else {"return_value": outcome}
            with patch("corpusfit.app.build_collection", **kwargs):
                response = self.client.post("/collections/build", data={"session_id": "s1"}, files=FILES)
            self.assertEqual(response.status_code, 200)
            self.assertEqual(job_registry.active_count(), 0)


def _post_form(connection: http.client.HTTPConnection, path: str, data: dict[str, str]):
    boundary = "corpusfit-test"
    parts = [
        f'--{boundary}\r\nContent-Disposition: form-data; name="{key}"\r\n\r\n{value}\r\n'
        for key, value in data.items()
    ]
    parts.append(
        f'--{boundary}\r\nContent-Disposition: form-data; name="files"; filename="doc.md"\r\n'
        "Content-Type: text/markdown\r\n\r\n# Doc\r\n"
    )
    body = ("".join(parts) + f"--{boundary}--\r\n").encode()
    connection.request(
        "POST",
        path,
        body=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    return connection.getresponse()


class DisconnectTests(unittest.TestCase):
    def test_disconnect_cancels_build_and_increment(self) -> None:
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()
        try:
            self.assertTrue(_wait_for(lambda: server.started))
            for path, target, data in (
                ("/collections/build", "build_collection", {"session_id": "s1"}),
                ("/collections/increment", "increment_collection", {"session_id": "s1", "corpus_id": "12"}),
            ):
                cancelled = threading.Event()

                def slow_job(*_args, on_progress=None, **_kwargs):
                    on_progress({"type": "progress", "percent": 10})
                    deadline = time.monotonic() + 10
                    try:
                        while time.monotonic() < deadline:
                            check_cancelled()
                            time.sleep(0.02)
                    except JobCancelled:
                        cancelled.set()
                        raise
                    return _result()

                with (
                    patch.dict(os.environ, {"CORPUSFIT_CANCEL_GRACE_SECONDS": "0.05"}),
                    patch(f"corpusfit.app.{target}", side_effect=slow_job),
                ):
                    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                    response = _post_form(connection, path, data)
                    self.assertEqual(response.status, 200)
                    self.assertIn(b"progress", response.readline())
                    other = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                    busy = _post_form(other, path, data)
                    self.assertEqual(busy.status, 409)
                    other.close()
                    response.close()
                    connection.close()
                    self.assertTrue(cancelled.wait(5))
                    self.assertTrue(_wait_for(lambda: job_registry.active_count() == 0))
        finally:
            server.should_exit = True
            thread.join(5)


if __name__ == "__main__":
    unittest.main()
