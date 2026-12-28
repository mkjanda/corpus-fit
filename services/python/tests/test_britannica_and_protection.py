"""Tests for Encyclopedia Britannica (1911) querying, corpus auth, protection, and 200-page limit."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from corpusfit import (  # noqa: E402
    BRITANNICA_CORPUS_ID,
    BRITANNICA_CORPUS_LABEL,
    CORPUS_SOURCE_BRITANNICA,
    CORPUS_SOURCE_USER,
    EMBEDDING_DIM,
)
from corpusfit.app import app  # noqa: E402
from corpusfit.autoencoder import Autoencoder  # noqa: E402
from corpusfit.ingest import (  # noqa: E402
    ProtectedCorpusError,
    _cleanup_empty_document,
    _insert_document_header,
    delete_session_corpus,
    ingest_markdown,
    is_protected_corpus_id,
    prune_expired_session_corpora,
)
from corpusfit.pages import PAGE_LIMIT, PageLimitError, enforce_page_limit  # noqa: E402
from corpusfit.pipeline import ask_collection, increment_collection  # noqa: E402
from corpusfit.project import encoder_path  # noqa: E402
from corpusfit.retrieve import (  # noqa: E402
    RetrieveError,
    RetrieveResult,
    RetrievedChunk,
    UnauthorizedCorpusError,
    retrieve,
)


class BritannicaQueryAndAuthTests(unittest.TestCase):
    def test_ask_britannica_works_without_user_session_corpus(self) -> None:
        fake_result = RetrieveResult(
            corpus_id=BRITANNICA_CORPUS_ID,
            question="What is a barometer?",
            question_chunks=(),
            corpus_chunk_count=12000,
            candidate_count=12,
            keep_count=1,
            hits=(
                RetrievedChunk(
                    chunk_id=101,
                    document_id=1,
                    body="A barometer measures atmospheric pressure.",
                    metadata={"title": "Barometer"},
                    similarity_32=0.93,
                    similarity_256=0.84,
                    similarity_1500=0.91,
                ),
            ),
            retrieval_path="32d->256d->full",
            coarse_candidate_count=40,
            coarse_threshold=0.90,
            manifold_threshold=0.75,
        )
        events: list[dict] = []
        with (
            patch(
                "corpusfit.pipeline.connect",
                side_effect=AssertionError("Britannica query should not check session ownership"),
            ),
            patch("corpusfit.embed.voyage_configured", return_value=False),
            patch("corpusfit.pipeline.qwen_reachable", return_value=False),
            patch("corpusfit.pipeline.claude_configured", return_value=False),
            patch("corpusfit.pipeline.retrieve", return_value=fake_result) as retrieve_mock,
            patch(
                "corpusfit.pipeline.rewrite_from_passages",
                return_value={
                    "rewritten_answer": "A barometer measures atmospheric pressure.",
                    "rewrite_used": True,
                    "rewrite_model": "qwen3:14b",
                    "rewrite_fallback": None,
                },
            ),
        ):
            payload = ask_collection(
                "What is a barometer?",
                corpus_source=CORPUS_SOURCE_BRITANNICA,
                session_id="",
                on_progress=events.append,
            )

        retrieve_mock.assert_called_once()
        self.assertEqual(retrieve_mock.call_args.args[1], BRITANNICA_CORPUS_ID)
        self.assertEqual(payload["corpus_id"], BRITANNICA_CORPUS_ID)
        self.assertEqual(payload["corpus_source"], CORPUS_SOURCE_BRITANNICA)
        self.assertEqual(payload["corpus_label"], BRITANNICA_CORPUS_LABEL)
        self.assertEqual(len(payload["hits"]), 1)
        self.assertTrue(
            any("Britannica" in str(ev.get("message") or "") for ev in events)
        )

    def test_ask_rejects_unauthorized_arbitrary_corpus_ids(self) -> None:
        conn = MagicMock()
        with (
            patch("corpusfit.pipeline.connect", return_value=conn),
            patch("corpusfit.ingest.corpus_session_id", return_value="other-session"),
        ):
            with self.assertRaises(UnauthorizedCorpusError):
                ask_collection(
                    "Secret question?",
                    corpus_id=99,
                    session_id="my-session",
                    corpus_source=CORPUS_SOURCE_USER,
                )

        # Trying to query corpus 1 under user source is rejected
        with self.assertRaises(UnauthorizedCorpusError):
            ask_collection(
                "Secret question?",
                corpus_id=1,
                session_id="my-session",
                corpus_source=CORPUS_SOURCE_USER,
            )

        # Trying to pass corpus_id != 1 under Britannica source is rejected
        with self.assertRaises(UnauthorizedCorpusError):
            ask_collection(
                "Secret question?",
                corpus_id=2,
                session_id="my-session",
                corpus_source=CORPUS_SOURCE_BRITANNICA,
            )

        # Empty session_id for user corpus is rejected
        with self.assertRaises(UnauthorizedCorpusError):
            ask_collection(
                "Secret question?",
                corpus_id=5,
                session_id="",
                corpus_source=CORPUS_SOURCE_USER,
            )

    def test_britannica_empty_dev_db_returns_helpful_message(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Case 1: missing 1.npz encoder in fresh dev environment
            with self.assertRaises(RetrieveError) as missing_enc:
                retrieve("What is a steam engine?", BRITANNICA_CORPUS_ID, encoder_root=root)
            self.assertIn("The Encyclopedia Britannica (1911)", str(missing_enc.exception))
            self.assertIn("corpus #1", str(missing_enc.exception))

            # Case 2: encoder exists, but MariaDB corpus 1 has 0 chunks
            rng = np.random.default_rng(7)
            model = Autoencoder(input_dim=EMBEDDING_DIM, rng=rng)
            model.discard_decoder()
            model.save_encoder(encoder_path(root, str(BRITANNICA_CORPUS_ID)))

            cursor = MagicMock()
            cursor.fetchone.return_value = (0, 0)
            conn = MagicMock()
            conn.cursor.return_value.__enter__.return_value = cursor
            conn.cursor.return_value.__exit__.return_value = False
            conn.corpusfit_paramstyle = "format"

            with self.assertRaises(RetrieveError) as empty_db:
                retrieve(
                    "What is a steam engine?",
                    BRITANNICA_CORPUS_ID,
                    connection=conn,
                    encoder_root=root,
                    embed_fn=lambda texts: [[0.1] * EMBEDDING_DIM for _ in texts],
                )
            self.assertIn("The Encyclopedia Britannica (1911)", str(empty_db.exception))
            self.assertIn("no indexed passages", str(empty_db.exception))

    def test_fastapi_ask_and_retrieve_endpoints_validate_sources(self) -> None:
        client = TestClient(app)

        fake_payload = {
            "corpus_id": 1,
            "corpus_source": "britannica",
            "corpus_label": BRITANNICA_CORPUS_LABEL,
            "hits": [],
            "question": "What is a comet?",
        }
        with patch("corpusfit.app.ask_collection", return_value=fake_payload) as ask_mock:
            res_ask = client.post(
                "/ask",
                json={"question": "What is a comet?", "corpus_source": "britannica"},
            )
            self.assertEqual(res_ask.status_code, 200)
            self.assertEqual(res_ask.json()["corpus_id"], 1)
            ask_mock.assert_called_once_with(
                "What is a comet?",
                None,
                session_id="",
                corpus_source="britannica",
            )

            res_retrieve = client.post(
                "/retrieve",
                json={"question": "What is a comet?", "corpus_source": "britannica"},
            )
            self.assertEqual(res_retrieve.status_code, 200)

        # Unauthorized arbitrary corpus returns HTTP 403
        with patch(
            "corpusfit.app.ask_collection",
            side_effect=UnauthorizedCorpusError("not yours"),
        ):
            res_forbidden = client.post(
                "/ask",
                json={
                    "question": "What is a comet?",
                    "corpus_id": 42,
                    "session_id": "sess-a",
                    "corpus_source": "user",
                },
            )
            self.assertEqual(res_forbidden.status_code, 403)


class CorpusOneProtectionTests(unittest.TestCase):
    def test_corpus_one_is_protected_from_append_and_incremental_train(self) -> None:
        self.assertTrue(is_protected_corpus_id(1))
        self.assertFalse(is_protected_corpus_id(2))

        conn = MagicMock()
        with self.assertRaises(ProtectedCorpusError):
            _insert_document_header(
                conn,
                "intruder.md",
                "# Attempt\n\nBody.",
                corpus_id=1,
                session_id="sess-1",
            )

        with self.assertRaises(ProtectedCorpusError):
            ingest_markdown(
                "# Attempt\n\nBody.",
                "intruder.md",
                connection=conn,
                corpus_id=1,
                session_id="sess-1",
                embed_fn=lambda texts: [[0.0] * EMBEDDING_DIM for _ in texts],
            )

        with tempfile.TemporaryDirectory() as tmp:
            doc = Path(tmp) / "extra.md"
            doc.write_text("# Extra\n\nText.", encoding="utf-8")
            with self.assertRaises(ProtectedCorpusError):
                increment_collection([doc], corpus_id=1, session_id="sess-1")

    def test_corpus_one_is_protected_from_deletion_cleanup_and_session_pruning(self) -> None:
        cursor = MagicMock()
        cursor.rowcount = 2
        conn = MagicMock()
        conn.cursor.return_value.__enter__.return_value = cursor
        conn.cursor.return_value.__exit__.return_value = False
        conn.corpusfit_paramstyle = "format"

        # 1. Explicit delete_session_corpus refuses corpus 1
        with self.assertRaises(ProtectedCorpusError):
            delete_session_corpus(conn, 1, session_id="sess-1")
        cursor.execute.assert_not_called()

        # 2. _cleanup_empty_document refuses to DELETE corpus 1
        _cleanup_empty_document(conn, document_id=10, created_corpus_id=1)
        executed = [str(call.args[0]) for call in cursor.execute.call_args_list]
        self.assertFalse(any(sql.startswith("DELETE FROM corpus") for sql in executed))
        self.assertTrue(
            any("corpus_id != 1" in sql for sql in executed if sql.startswith("DELETE FROM documents"))
        )

        # 3. prune_expired_session_corpora SQL unconditionally excludes id = 1
        cursor.execute.reset_mock()
        cursor.fetchall.return_value = [(7,), (8,)]
        pruned = prune_expired_session_corpora(conn, max_age_hours=24)
        self.assertEqual(pruned, 2)
        executed = [str(call.args[0]) for call in cursor.execute.call_args_list]
        self.assertTrue(any("id != 1" in sql for sql in executed))
        self.assertTrue(any(sql.startswith("SELECT id FROM corpus") for sql in executed))
        self.assertTrue(any(sql.startswith("DELETE FROM corpus") for sql in executed))
        self.assertFalse(any("DELETE FROM corpus" in sql and "id = 1" in sql for sql in executed))

        # 4. New user session corpus reserves AUTO_INCREMENT >= 2 so fresh DB never assigns id=1
        cursor.execute.reset_mock()
        cursor.lastrowid = 2
        _insert_document_header(
            conn,
            "user.md",
            "# User Doc\n\nBody.",
            corpus_id=None,
            session_id="sess-new",
        )
        insert_sqls = [str(call.args[0]) for call in cursor.execute.call_args_list]
        self.assertTrue(any("ALTER TABLE corpus AUTO_INCREMENT = 2" in sql for sql in insert_sqls))

    def test_fastapi_blocks_mutating_corpus_one_via_train_and_increment(self) -> None:
        client = TestClient(app)

        res_train = client.post(
            "/train",
            json={"collection_id": "1", "vectors": [[0.1, 0.2, 0.3]]},
        )
        self.assertEqual(res_train.status_code, 403)
        self.assertIn("read-only", res_train.json()["detail"].lower())

        res_inc = client.post(
            "/collections/increment",
            data={"session_id": "sess-1", "corpus_id": "1"},
            files={"files": ("notes.md", b"# Hello\n\nWorld.", "text/markdown")},
        )
        self.assertEqual(res_inc.status_code, 403)
        self.assertIn("read-only", res_inc.json()["detail"].lower())


class TwoHundredPageLimitTests(unittest.TestCase):
    def test_page_limit_is_200_across_helpers_and_api(self) -> None:
        self.assertEqual(PAGE_LIMIT, 200)
        enforce_page_limit(200)
        with self.assertRaises(PageLimitError):
            enforce_page_limit(201)

        client = TestClient(app)
        res = client.post(
            "/pages",
            files={"files": ("notes.txt", b"hello world", "text/plain")},
        )
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json()["limit"], 200)


if __name__ == "__main__":
    unittest.main()
