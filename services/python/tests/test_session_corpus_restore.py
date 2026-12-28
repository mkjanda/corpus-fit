"""Session restore, two-week corpus expiry, and corpus #1 protection."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from corpusfit.app import app  # noqa: E402
from corpusfit.ingest import (  # noqa: E402
    SESSION_CORPUS_MAX_AGE_HOURS,
    SESSION_CORPUS_TTL_DAYS,
    load_session_corpus,
    prune_expired_session_corpora,
    touch_corpus_last_access,
)


def _utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _live_connect():
    try:
        from corpusfit.ingest import connect

        conn = connect()
        with conn.cursor() as cursor:
            cursor.execute("SHOW TABLES LIKE 'corpus'")
            if cursor.fetchone() is None:
                conn.close()
                return None
        return conn
    except Exception:
        return None


class SessionCorpusRestoreTests(unittest.TestCase):
    def test_default_prune_window_is_two_weeks(self) -> None:
        self.assertEqual(SESSION_CORPUS_TTL_DAYS, 14)
        self.assertEqual(SESSION_CORPUS_MAX_AGE_HOURS, 24.0 * 14)

    def test_prune_sql_never_selects_corpus_one(self) -> None:
        cursor = MagicMock()
        cursor.fetchall.return_value = []
        conn = MagicMock()
        conn.cursor.return_value.__enter__.return_value = cursor
        conn.cursor.return_value.__exit__.return_value = False
        conn.corpusfit_paramstyle = "format"

        pruned = prune_expired_session_corpora(conn)
        self.assertEqual(pruned, 0)
        select_sql = str(cursor.execute.call_args.args[0])
        self.assertIn("id != 1", select_sql)
        self.assertIn("last_access IS NOT NULL", select_sql)
        self.assertNotIn("last_access IS NULL", select_sql)
        self.assertIn("DATE_SUB(NOW(), INTERVAL", select_sql)
        self.assertEqual(
            cursor.execute.call_args.args[1][0],
            int(SESSION_CORPUS_MAX_AGE_HOURS * 3600),
        )

    def test_touch_last_access_refuses_corpus_one(self) -> None:
        cursor = MagicMock()
        conn = MagicMock()
        conn.cursor.return_value.__enter__.return_value = cursor
        conn.cursor.return_value.__exit__.return_value = False
        conn.corpusfit_paramstyle = "format"
        self.assertFalse(touch_corpus_last_access(conn, 1, session_id="sess-1"))
        cursor.execute.assert_not_called()

    def test_load_session_corpus_requires_matching_session(self) -> None:
        cursor = MagicMock()
        cursor.fetchone.side_effect = [
            (12, "other-session", _utcnow()),
        ]
        cursor.fetchall.return_value = []
        conn = MagicMock()
        conn.cursor.return_value.__enter__.return_value = cursor
        conn.cursor.return_value.__exit__.return_value = False
        conn.corpusfit_paramstyle = "format"

        with patch("corpusfit.ingest.prune_expired_session_corpora", return_value=0):
            loaded = load_session_corpus(conn, "my-session", touch=False)
        self.assertIsNone(loaded)

    def test_fastapi_session_restore_uses_session_id_only(self) -> None:
        client = TestClient(app)
        missing = client.get("/collections/session")
        self.assertEqual(missing.status_code, 200)
        self.assertIsNone(missing.json()["corpus"])
        self.assertFalse(missing.json()["has_session"])

        fake_corpus = {
            "corpus_id": 12,
            "documents": [{"id": 1, "filename": "notes.md", "page_count": 3}],
            "page_count": 3,
            "document_count": 1,
            "trained": True,
            "ready_to_train": False,
            "ready_to_ask": True,
        }
        conn = MagicMock()
        with (
            patch("corpusfit.app.connect", return_value=conn),
            patch("corpusfit.app.load_session_corpus", return_value=fake_corpus) as load_mock,
        ):
            restored = client.get("/collections/session", params={"session_id": "sess-owner"})
        self.assertEqual(restored.status_code, 200)
        self.assertEqual(restored.json()["corpus"]["corpus_id"], 12)
        load_mock.assert_called_once()
        self.assertEqual(load_mock.call_args.args[1], "sess-owner")


@unittest.skipUnless(_live_connect() is not None, "MariaDB is not reachable")
class LiveSessionExpiryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.conn = _live_connect()
        assert cls.conn is not None

    @classmethod
    def tearDownClass(cls) -> None:
        if cls.conn is not None:
            cls.conn.close()

    def setUp(self) -> None:
        self.encoder_tmp = tempfile.TemporaryDirectory()
        self.encoder_dir = Path(self.encoder_tmp.name)
        with self.conn.cursor() as cursor:
            cursor.execute("DELETE FROM corpus WHERE id != 1")
            cursor.execute(
                "INSERT INTO corpus (id, session_id, last_access) VALUES (1, NULL, %s) "
                "ON DUPLICATE KEY UPDATE session_id = NULL, last_access = VALUES(last_access)",
                (_utcnow() - timedelta(days=400),),
            )
            (self.encoder_dir / "1.npz").write_bytes(b"britannica")
        self.conn.commit()

    def tearDown(self) -> None:
        self.encoder_tmp.cleanup()

    def _insert_corpus(
        self,
        *,
        session_id: str,
        last_access: datetime,
        filename: str,
        page_count: int,
        trained: bool = True,
    ) -> int:
        with self.conn.cursor() as cursor:
            cursor.execute(
                "INSERT INTO corpus (session_id, last_access) VALUES (%s, %s)",
                (session_id, last_access),
            )
            corpus_id = int(cursor.lastrowid)
            cursor.execute(
                "INSERT INTO documents (filename, corpus_id, markdown, page_count) "
                "VALUES (%s, %s, %s, %s)",
                (filename, corpus_id, f"# {filename}\n", page_count),
            )
            document_id = int(cursor.lastrowid)
            cursor.execute(
                "INSERT INTO chunks (document_id, body, metadata) VALUES (%s, %s, %s)",
                (document_id, "chunk", "{}"),
            )
        self.conn.commit()
        (self.encoder_dir / f"{corpus_id}.npz").write_bytes(b"encoder")
        return corpus_id

    def test_corpus_one_is_never_pruned(self) -> None:
        prune_expired_session_corpora(self.conn, encoder_dir=self.encoder_dir)
        with self.conn.cursor() as cursor:
            cursor.execute("SELECT id, last_access FROM corpus WHERE id = 1")
            row = cursor.fetchone()
        self.assertIsNotNone(row)
        self.assertEqual(int(row[0]), 1)
        self.assertTrue((self.encoder_dir / "1.npz").is_file())

    def test_corpus_idle_for_more_than_14_days_is_deleted(self) -> None:
        stale_id = self._insert_corpus(
            session_id="sess-stale",
            last_access=_utcnow() - timedelta(days=15),
            filename="old.md",
            page_count=2,
        )
        pruned = prune_expired_session_corpora(self.conn, encoder_dir=self.encoder_dir)
        self.assertGreaterEqual(pruned, 1)
        with self.conn.cursor() as cursor:
            cursor.execute("SELECT id FROM corpus WHERE id = %s", (stale_id,))
            self.assertIsNone(cursor.fetchone())
            cursor.execute("SELECT id FROM documents WHERE corpus_id = %s", (stale_id,))
            self.assertIsNone(cursor.fetchone())
            cursor.execute("SELECT id FROM corpus WHERE id = 1")
            self.assertIsNotNone(cursor.fetchone())
        self.assertFalse((self.encoder_dir / f"{stale_id}.npz").is_file())
        self.assertTrue((self.encoder_dir / "1.npz").is_file())

    def test_null_last_access_is_not_treated_as_expired(self) -> None:
        corpus_id = self._insert_corpus(
            session_id="sess-null",
            last_access=_utcnow(),
            filename="pending.md",
            page_count=1,
        )
        with self.conn.cursor() as cursor:
            cursor.execute(
                "UPDATE corpus SET last_access = NULL WHERE id = %s AND id != 1",
                (corpus_id,),
            )
        self.conn.commit()
        prune_expired_session_corpora(self.conn, encoder_dir=self.encoder_dir)
        with self.conn.cursor() as cursor:
            cursor.execute("SELECT id FROM corpus WHERE id = %s", (corpus_id,))
            self.assertIsNotNone(cursor.fetchone())

    def test_corpus_accessed_within_14_days_is_kept(self) -> None:
        live_id = self._insert_corpus(
            session_id="sess-live",
            last_access=_utcnow() - timedelta(days=13),
            filename="fresh.md",
            page_count=5,
        )
        prune_expired_session_corpora(self.conn, encoder_dir=self.encoder_dir)
        with self.conn.cursor() as cursor:
            cursor.execute("SELECT id FROM corpus WHERE id = %s", (live_id,))
            self.assertIsNotNone(cursor.fetchone())
        loaded = load_session_corpus(
            self.conn,
            "sess-live",
            encoder_dir=self.encoder_dir,
        )
        self.assertIsNotNone(loaded)
        assert loaded is not None
        self.assertEqual(loaded["corpus_id"], live_id)
        self.assertEqual(loaded["page_count"], 5)
        self.assertEqual(loaded["documents"][0]["filename"], "fresh.md")
        self.assertTrue(loaded["ready_to_ask"])

        other = load_session_corpus(
            self.conn,
            "sess-other",
            encoder_dir=self.encoder_dir,
            touch=False,
        )
        self.assertIsNone(other)

    def test_get_equivalent_load_restores_owning_session_only(self) -> None:
        corpus_id = self._insert_corpus(
            session_id="sess-restore",
            last_access=_utcnow() - timedelta(days=1),
            filename="restore.md",
            page_count=7,
        )
        restored = load_session_corpus(
            self.conn,
            "sess-restore",
            encoder_dir=self.encoder_dir,
        )
        self.assertIsNotNone(restored)
        assert restored is not None
        self.assertEqual(restored["corpus_id"], corpus_id)
        self.assertEqual(restored["documents"][0]["page_count"], 7)

        missing = load_session_corpus(self.conn, "", encoder_dir=self.encoder_dir)
        self.assertIsNone(missing)
        unknown = load_session_corpus(
            self.conn,
            "sess-missing",
            encoder_dir=self.encoder_dir,
        )
        self.assertIsNone(unknown)


if __name__ == "__main__":
    unittest.main()
