"""Tests for clearing a corpus and the persistent per-user page allowance."""

from __future__ import annotations

import json
import os
import random
import sys
import tempfile
import unittest
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from corpusfit import usage  # noqa: E402
from corpusfit.app import CLEAR_BLOCKED_MESSAGE, CLIENT_IP_HEADER, SESSION_HEADER, app  # noqa: E402
from corpusfit.fit import FitError  # noqa: E402
from corpusfit.ingest import _param, connect  # noqa: E402
from corpusfit.jobs import CancelToken, JobCancelled, job_registry, use_cancel_token, user_keys  # noqa: E402
from corpusfit.pages import PAGE_LIMIT, PageLimitError  # noqa: E402
from corpusfit.pipeline import build_collection  # noqa: E402


def _database_available() -> bool:
    try:
        connect().close()
        return True
    except Exception:
        return False


def _text(pages: int, seed: int) -> bytes:
    rng = random.Random(seed)
    words = ["".join(rng.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(6)) for _ in range(400)]
    body = " ".join(rng.choice(words) for _ in range(pages * 3000 // 7))
    return body[: pages * 3000 - 10].encode()


class UsageUnitTests(unittest.TestCase):
    def setUp(self) -> None:
        self.client = TestClient(app, client=("127.0.0.1", 50000))

    def test_enforce_reports_remaining(self) -> None:
        usage.enforce_page_usage(2400, 100)
        with self.assertRaises(PageLimitError) as raised:
            usage.enforce_page_usage(2400, 101)
        self.assertIn("only 100", str(raised.exception))

    def test_clear_rejects_britannica_without_touching_database(self) -> None:
        with patch("corpusfit.app.connect") as connect_mock:
            response = self.client.post("/collections/clear", json={"session_id": "s1", "corpus_id": 1})
        self.assertEqual(response.status_code, 403)
        connect_mock.assert_not_called()

    def test_clear_refused_while_job_runs(self) -> None:
        holder = job_registry.acquire("s1", "203.0.113.50")
        try:
            with patch("corpusfit.app.connect") as connect_mock:
                same = self.client.post("/collections/clear", json={"session_id": "s1", "corpus_id": 12})
                network = self.client.post(
                    "/collections/clear",
                    json={"session_id": "s2", "corpus_id": 12},
                    headers={CLIENT_IP_HEADER: "203.0.113.50"},
                )
        finally:
            job_registry.release(holder)
        self.assertEqual(same.status_code, 409)
        self.assertEqual(same.json()["detail"], CLEAR_BLOCKED_MESSAGE)
        self.assertEqual(network.status_code, 409)
        connect_mock.assert_not_called()

    def test_crawl_is_capped_by_remaining_allowance(self) -> None:
        result = SimpleNamespace(to_dict=lambda: {"ok": True})
        headers = {SESSION_HEADER: "s1", CLIENT_IP_HEADER: "203.0.113.51"}
        with (
            patch("corpusfit.app._page_usage", return_value=usage.PageUsage(used=PAGE_LIMIT - 7)) as lookup,
            patch("corpusfit.app.crawl_site", return_value=result) as crawl,
        ):
            response = self.client.post("/crawl", json={"url": "https://example.com"}, headers=headers)
        self.assertEqual(response.status_code, 200)
        lookup.assert_called_once_with("s1", "203.0.113.51")
        self.assertEqual(crawl.call_args.kwargs["remaining_page_budget"], 7)

        with (
            patch("corpusfit.app._page_usage", return_value=usage.PageUsage(used=PAGE_LIMIT)),
            patch("corpusfit.app.crawl_site") as crawl,
        ):
            response = self.client.post("/crawl", json={"url": "https://example.com"}, headers=headers)
        self.assertEqual(response.status_code, 400)
        crawl.assert_not_called()


@unittest.skipUnless(_database_available(), "local MariaDB is not reachable or login failed")
class UsageDatabaseTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.encoders = self.root / "encoders"
        self.encoders.mkdir()
        self.session = f"usage-{uuid.uuid4().hex}"
        self.other = f"usage-{uuid.uuid4().hex}"
        self.ip = f"2001:db8:{uuid.uuid4().int % 65535:x}:{uuid.uuid4().int % 65535:x}::1"
        self.patches = [
            patch.dict(os.environ, {"CORPUSFIT_ENCODER_DIR": str(self.encoders), "CORPUSFIT_EMBED_PROVIDER": "stub"}),
            patch("corpusfit.app.ENCODER_DIR", self.encoders),
        ]
        for item in self.patches:
            item.start()
        self.client = TestClient(app, client=("127.0.0.1", 50000))
        self.conn = connect()
        usage.ensure_page_usage_table(self.conn)

    def tearDown(self) -> None:
        mark = _param(self.conn)
        with self.conn.cursor() as cursor:
            for session in (self.session, self.other):
                cursor.execute(f"DELETE FROM corpus WHERE session_id = {mark} AND id != 1", (session,))
            for key in (*user_keys(self.session, self.ip), *user_keys(self.other, "198.51.100.99")):
                cursor.execute(f"DELETE FROM page_usage WHERE usage_key = {mark}", (usage._hash_key(key),))
        self.conn.commit()
        self.conn.close()
        for item in reversed(self.patches):
            item.stop()
        self.tmp.cleanup()

    def _headers(self, ip: str | None = None) -> dict[str, str]:
        return {CLIENT_IP_HEADER: ip or self.ip}

    def _train(self, pages: int, seed: int, *, session: str | None = None, corpus_id: int | None = None) -> dict:
        data = {"session_id": session or self.session}
        route = "/collections/build"
        if corpus_id is not None:
            route = "/collections/increment"
            data["corpus_id"] = str(corpus_id)
        response = self.client.post(
            route,
            data=data,
            files=[("files", (f"doc{seed}.txt", _text(pages, seed), "text/plain"))],
            headers=self._headers(),
        )
        self.assertEqual(response.status_code, 200)
        return [json.loads(line) for line in response.text.splitlines() if line.strip()][-1]

    def _usage(self, session: str | None = None, ip: str | None = None) -> dict:
        response = self.client.get(
            "/page-usage", params={"session_id": session or self.session}, headers=self._headers(ip)
        )
        self.assertEqual(response.status_code, 200)
        return response.json()

    def _count(self, sql: str, *args) -> int:
        with self.conn.cursor() as cursor:
            cursor.execute(sql.replace("?", _param(self.conn)), args)
            value = int(cursor.fetchone()[0])
        self.conn.commit()
        return value

    def _seed_usage(self, pages: int) -> None:
        usage._write_usage(self.conn, user_keys(self.session, self.ip), pages)

    def test_clear_removes_corpus_and_keeps_usage(self) -> None:
        done = self._train(3, 1)
        self.assertEqual(done["type"], "done", done)
        corpus_id = done["corpus_id"]
        self.assertTrue((self.encoders / f"{corpus_id}.npz").is_file())
        self.assertEqual(self._usage()["used"], 3)

        inc = self._train(2, 2, corpus_id=corpus_id)
        self.assertEqual(inc["type"], "done", inc)
        self.assertEqual(self._usage()["used"], 5)

        doc_id = self._count("SELECT MIN(id) FROM documents WHERE corpus_id = ?", corpus_id)
        response = self.client.post(
            "/collections/clear",
            json={"session_id": self.session, "corpus_id": corpus_id},
            headers=self._headers(),
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["cleared"], [corpus_id])
        self.assertEqual(response.json()["usage"]["remaining"], PAGE_LIMIT - 5)
        self.assertEqual(self._count("SELECT COUNT(*) FROM corpus WHERE id = ?", corpus_id), 0)
        self.assertEqual(self._count("SELECT COUNT(*) FROM documents WHERE corpus_id = ?", corpus_id), 0)
        self.assertEqual(self._count("SELECT COUNT(*) FROM chunks WHERE document_id = ?", doc_id), 0)
        self.assertFalse((self.encoders / f"{corpus_id}.npz").exists())
        self.assertEqual(job_registry.active_count(), 0)

        # Incognito on the same network and the same session elsewhere both keep it.
        self.assertEqual(self._usage(self.other)["used"], 5)
        self.assertEqual(self._usage(ip="198.51.100.99")["used"], 5)
        self.assertEqual(self._usage(self.other, "198.51.100.99")["used"], 0)

        again = self._train(1, 3)
        self.assertEqual(again["type"], "done", again)
        self.assertEqual(self._usage()["corpus_ids"], [again["corpus_id"]])
        self.assertEqual(self._usage()["used"], 6)

    def test_server_enforces_remaining_allowance(self) -> None:
        done = self._train(2, 4)
        corpus_id = done["corpus_id"]
        self._seed_usage(PAGE_LIMIT - 1)
        over = self._train(2, 5, corpus_id=corpus_id)
        self.assertEqual(over["type"], "error")
        self.assertIn("only 1", over["message"])
        incognito = self._train(2, 6, session=self.other)
        self.assertEqual(incognito["type"], "error")
        self.assertIn("only 1", incognito["message"])
        self.assertEqual(self._usage()["used"], PAGE_LIMIT - 1)
        self.assertEqual(self._train(1, 7, corpus_id=corpus_id)["type"], "done")
        self.assertEqual(self._usage()["remaining"], 0)

    def test_cannot_clear_another_sessions_corpus(self) -> None:
        corpus_id = self._train(1, 8)["corpus_id"]
        response = self.client.post(
            "/collections/clear", json={"session_id": self.other, "corpus_id": corpus_id}, headers=self._headers()
        )
        self.assertEqual(response.status_code, 403)
        self.assertEqual(self._count("SELECT COUNT(*) FROM corpus WHERE id = ?", corpus_id), 1)

    def test_legacy_corpus_pages_are_kept_on_clear(self) -> None:
        corpus_id = self._train(2, 9)["corpus_id"]
        with self.conn.cursor() as cursor:
            for key in user_keys(self.session, self.ip):
                cursor.execute(f"DELETE FROM page_usage WHERE usage_key = {_param(self.conn)}", (usage._hash_key(key),))
        self.conn.commit()
        cleared, after = usage.clear_session_corpora(
            self.conn, self.session, self.ip, corpus_id=corpus_id, encoder_dir=self.encoders
        )
        self.assertEqual(cleared, [corpus_id])
        self.assertEqual(after.used, 2)
        self.assertEqual(self._usage(self.other)["used"], 2)

    def test_usage_expires_after_idle_period_but_not_before_live_corpus(self) -> None:
        corpus_id = self._train(1, 10)["corpus_id"]
        mark = _param(self.conn)

        def age() -> None:
            with self.conn.cursor() as cursor:
                for key in user_keys(self.session, self.ip):
                    cursor.execute(
                        f"UPDATE page_usage SET last_activity = DATE_SUB(NOW(), INTERVAL 15 DAY) WHERE usage_key = {mark}",
                        (usage._hash_key(key),),
                    )
            self.conn.commit()

        age()
        self.assertEqual(self._usage()["used"], 1)
        self.assertEqual(self._usage(self.other)["used"], 1)
        usage.clear_session_corpora(self.conn, self.session, self.ip, corpus_id=corpus_id, encoder_dir=self.encoders)
        age()
        self.assertEqual(self._usage()["used"], 0)

    def _path(self, pages: int, seed: int) -> Path:
        path = self.root / f"file{seed}.txt"
        path.write_bytes(_text(pages, seed))
        return path

    def test_cancelled_failed_and_duplicate_jobs(self) -> None:
        token = CancelToken()

        def cancel_on_embed(event: dict) -> None:
            if event.get("stage") == "embedding":
                token.cancel()

        with use_cancel_token(token), usage.use_page_usage(usage.PageUsageJob(self.session, self.ip)):
            with self.assertRaises(JobCancelled):
                build_collection([self._path(2, 11)], session_id=self.session, on_progress=cancel_on_embed)
        self.assertEqual(self._usage()["used"], 0)

        with usage.use_page_usage(usage.PageUsageJob(self.session, self.ip)):
            with self.assertRaises(Exception):
                build_collection(
                    [self._path(2, 12)] * 3, session_id=self.session
                )
        self.assertEqual(self._usage()["used"], 0)

        with patch("corpusfit.pipeline.fit_corpus", side_effect=FitError("fit failed")):
            with usage.use_page_usage(usage.PageUsageJob(self.session, self.ip)):
                with self.assertRaises(FitError):
                    build_collection([self._path(2, 13)], session_id=self.session)
        after = self._usage()
        self.assertEqual(after["used"], 2)
        self.assertEqual(len(after["corpus_ids"]), 1)
        self.assertEqual(usage._active_jobs, {})
