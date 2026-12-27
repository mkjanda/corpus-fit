"""Tests for incremental collection training without a live MariaDB."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from corpusfit import EMBEDDING_DIM, MANIFOLD_DIM  # noqa: E402
from corpusfit.autoencoder import Autoencoder  # noqa: E402
from corpusfit.fit import (  # noqa: E402
    FitError,
    encoder_weights_changed,
    fine_tune_corpus,
    fit_corpus,
    replay_sample_indices,
)
from corpusfit.ingest import IngestError, IngestResult, connect  # noqa: E402
from corpusfit.pages import PageLimitError  # noqa: E402
from corpusfit.pipeline import increment_collection  # noqa: E402
from corpusfit.project import checkpoint_path, encoder_path  # noqa: E402


def _synthetic_vectors(count: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    basis = rng.normal(size=(8, EMBEDDING_DIM))
    coeffs = rng.normal(size=(count, 8))
    noise = 0.01 * rng.normal(size=(count, EMBEDDING_DIM))
    vectors = coeffs @ basis + noise
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return vectors / norms


class ReplaySampleTests(unittest.TestCase):
    def test_replay_is_deterministic_and_bounded(self) -> None:
        first = replay_sample_indices(20, 4, corpus_id=3)
        second = replay_sample_indices(20, 4, corpus_id=3)
        np.testing.assert_array_equal(first, second)
        self.assertGreaterEqual(len(first), 4)
        self.assertLessEqual(len(first), 20)
        self.assertEqual(len(set(first.tolist())), len(first))

    def test_replay_uses_every_existing_row_when_the_collection_is_small(self) -> None:
        chosen = replay_sample_indices(3, 10, corpus_id=1)
        self.assertEqual(len(chosen), 3)


class FineTuneCorpusTests(unittest.TestCase):
    def test_fine_tune_continues_from_saved_weights_and_reprojects(self) -> None:
        old_vectors = _synthetic_vectors(6, seed=3)
        new_vectors = _synthetic_vectors(3, seed=9)
        old_rows = [
            (100 + i, json.dumps(row.tolist()), 0) for i, row in enumerate(old_vectors)
        ]
        new_rows = [
            (200 + i, json.dumps(row.tolist()), 1) for i, row in enumerate(new_vectors)
        ]

        cursor = MagicMock()
        cursor.fetchall.return_value = [(chunk_id, raw) for chunk_id, raw, _flag in old_rows]
        conn = MagicMock()
        conn.cursor.return_value.__enter__.return_value = cursor
        conn.cursor.return_value.__exit__.return_value = False
        conn.corpusfit_paramstyle = "qmark"

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fit_corpus(
                4,
                connection=conn,
                epochs=3,
                batch_size=6,
                encoder_root=root,
            )
            encoder_file = encoder_path(root, "4")
            before = Autoencoder.load_encoder(encoder_file)
            self.assertTrue(checkpoint_path(root, "4").is_file())

            cursor.fetchall.return_value = old_rows + new_rows
            cursor.execute.reset_mock()
            cursor.executemany.reset_mock()
            result = fine_tune_corpus(
                4,
                connection=conn,
                epochs=3,
                batch_size=6,
                encoder_root=root,
            )
            after = Autoencoder.load_encoder(encoder_file)
            self.assertEqual(result.corpus_id, 4)
            self.assertEqual(result.chunk_count, 9)
            self.assertEqual(result.new_chunk_count, 3)
            self.assertGreaterEqual(result.replay_count, 1)
            self.assertTrue(result.encoder_changed)
            self.assertTrue(encoder_weights_changed(before, after))

            update_rows = [
                row
                for call in cursor.executemany.call_args_list
                if str(call.args[0]).startswith("UPDATE chunks SET vector_256")
                for row in call.args[1]
            ]
            self.assertEqual(len(update_rows), 9)
            projected_ids = [row[1] for row in update_rows]
            self.assertEqual(projected_ids, [100, 101, 102, 103, 104, 105, 200, 201, 202])
            first_payload = json.loads(update_rows[0][0])
            self.assertEqual(len(first_payload), MANIFOLD_DIM)

    def test_fine_tune_requires_new_chunks(self) -> None:
        vectors = _synthetic_vectors(4, seed=2)
        rows = [(10 + i, json.dumps(row.tolist()), 0) for i, row in enumerate(vectors)]
        cursor = MagicMock()
        cursor.fetchall.return_value = rows
        conn = MagicMock()
        conn.cursor.return_value.__enter__.return_value = cursor
        conn.cursor.return_value.__exit__.return_value = False
        conn.corpusfit_paramstyle = "format"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = Autoencoder(rng=np.random.default_rng(0))
            model.train(vectors, epochs=2, batch_size=4)
            model.save_checkpoint(checkpoint_path(root, "8"))
            model.discard_decoder()
            model.save_encoder(encoder_path(root, "8"))
            with self.assertRaises(FitError):
                fine_tune_corpus(8, connection=conn, epochs=1, encoder_root=root)


class IncrementCollectionTests(unittest.TestCase):
    def test_increment_keeps_corpus_and_enforces_combined_page_limit(self) -> None:
        conn = MagicMock()
        events: list[dict] = []

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            encoder_path(root, "12").write_bytes(b"encoder")
            new_file = root / "extra.md"
            new_file.write_text("# Extra\n\nMore notes.\n", encoding="utf-8")

            with (
                patch("corpusfit.pipeline.connect", return_value=conn),
                patch("corpusfit.pipeline.encoder_dir", return_value=root),
                patch("corpusfit.pipeline.corpus_session_id", return_value="sess-1"),
                patch("corpusfit.pipeline.corpus_stored_page_count", return_value=198),
                patch("corpusfit.pipeline.corpus_document_count", return_value=2),
                patch("corpusfit.pipeline.ensure_document_page_count"),
                patch("corpusfit.pipeline.measure_files") as measure,
                patch("corpusfit.pipeline.load_cleaned_markdown") as cleaned,
                patch("corpusfit.pipeline.ingest_markdown") as ingest,
                patch("corpusfit.pipeline.fine_tune_corpus") as finetune,
                patch("corpusfit.embed.voyage_configured", return_value=False),
                patch("corpusfit.pipeline.qwen_reachable", return_value=False),
            ):
                measure.return_value = (
                    [
                        type(
                            "Count",
                            (),
                            {
                                "filename": "extra.md",
                                "pages": 3,
                                "detail": "Estimated 3 pages.",
                            },
                        )()
                    ],
                    3,
                )
                with self.assertRaises(PageLimitError) as raised:
                    increment_collection(
                        [new_file],
                        corpus_id=12,
                        session_id="sess-1",
                        on_progress=events.append,
                    )
                self.assertIn("already trained", str(raised.exception))
                ingest.assert_not_called()
                finetune.assert_not_called()

    def test_increment_ingests_into_existing_corpus_then_fine_tunes(self) -> None:
        conn = MagicMock()
        events: list[dict] = []

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            encoder_path(root, "12").write_bytes(b"encoder")
            new_file = root / "extra.md"
            new_file.write_text("# Extra\n\nMore notes.\n", encoding="utf-8")

            with (
                patch("corpusfit.pipeline.connect", return_value=conn),
                patch("corpusfit.pipeline.encoder_dir", return_value=root),
                patch("corpusfit.pipeline.corpus_session_id", return_value="sess-1"),
                patch("corpusfit.pipeline.corpus_stored_page_count", return_value=4),
                patch("corpusfit.pipeline.corpus_document_count", return_value=2),
                patch("corpusfit.pipeline.ensure_document_page_count"),
                patch("corpusfit.pipeline.measure_files") as measure,
                patch("corpusfit.pipeline.load_cleaned_markdown") as cleaned,
                patch("corpusfit.pipeline.ingest_markdown") as ingest,
                patch("corpusfit.pipeline.fine_tune_corpus") as finetune,
                patch("corpusfit.embed.voyage_configured", return_value=False),
                patch("corpusfit.pipeline.qwen_reachable", return_value=False),
            ):
                measure.return_value = (
                    [
                        type(
                            "Count",
                            (),
                            {
                                "filename": "extra.md",
                                "pages": 1,
                                "detail": "Estimated 1 page.",
                            },
                        )()
                    ],
                    1,
                )
                cleaned.return_value = ("extra.md", "# Extra\n\nMore notes.\n")
                ingest.return_value = IngestResult(
                    corpus_id=12,
                    document_id=9,
                    filename="extra.md",
                    chunk_count=2,
                )
                finetune.return_value = type(
                    "Fit",
                    (),
                    {
                        "chunk_count": 8,
                        "reconstruction_loss": 0.0123,
                        "encoder_changed": True,
                    },
                )()
                result = increment_collection(
                    [new_file],
                    corpus_id=12,
                    session_id="sess-1",
                    document_types=["analytical"],
                    on_progress=events.append,
                )

        self.assertEqual(result.corpus_id, 12)
        self.assertEqual(result.document_count, 3)
        self.assertEqual(result.chunk_count, 8)
        self.assertEqual(result.page_count, 5)
        ingest.assert_called_once()
        self.assertEqual(ingest.call_args.kwargs["corpus_id"], 12)
        self.assertEqual(ingest.call_args.kwargs["document_type"], "analytical")
        finetune.assert_called_once()
        self.assertEqual(finetune.call_args.args[0], 12)
        messages = " ".join(str(event.get("message") or "") for event in events)
        self.assertIn("already trained", messages)
        self.assertIn("saved encoder", messages)
        self.assertTrue(any(event.get("percent") == 100 for event in events))

    def test_increment_rejects_another_session(self) -> None:
        conn = MagicMock()
        with tempfile.TemporaryDirectory() as tmp:
            new_file = Path(tmp) / "extra.md"
            new_file.write_text("notes", encoding="utf-8")
            with (
                patch("corpusfit.pipeline.connect", return_value=conn),
                patch("corpusfit.pipeline.corpus_session_id", return_value="other"),
                patch("corpusfit.pipeline.ensure_document_page_count"),
                patch("corpusfit.pipeline.measure_files") as measure,
            ):
                measure.return_value = (
                    [
                        type(
                            "Count",
                            (),
                            {"filename": "extra.md", "pages": 1, "detail": "1 page"},
                        )()
                    ],
                    1,
                )
                with self.assertRaises(IngestError):
                    increment_collection(
                        [new_file], corpus_id=12, session_id="sess-1"
                    )


def _database_available() -> bool:
    conn = None
    try:
        conn = connect()
        ping = getattr(conn, "ping", None)
        if callable(ping):
            try:
                ping(reconnect=False)
            except TypeError:
                ping()
        return True
    except Exception:
        return False
    finally:
        if conn is not None:
            conn.close()


@unittest.skipUnless(_database_available(), "local MariaDB is not reachable or login failed")
class LiveIncrementalPipelineTests(unittest.TestCase):
    def test_build_then_increment_keeps_corpus_and_projects_every_chunk(self) -> None:
        from corpusfit.pipeline import build_collection, increment_collection

        with tempfile.TemporaryDirectory() as tmp:
            first = Path(tmp) / "first.md"
            second = Path(tmp) / "second.md"
            first.write_text(
                "# Engines\n\nA piston compresses the mixture in the cylinder.\n",
                encoding="utf-8",
            )
            second.write_text(
                "# Cooling\n\nThe radiator sheds heat from the coolant loop.\n",
                encoding="utf-8",
            )
            built = build_collection([first], session_id="live-sess")
            added = increment_collection(
                [second],
                corpus_id=built.corpus_id,
                session_id="live-sess",
            )

        self.assertEqual(added.corpus_id, built.corpus_id)
        self.assertGreater(added.document_count, built.document_count)
        self.assertGreater(added.chunk_count, built.chunk_count)

        conn = connect()
        try:
            with conn.cursor() as cursor:
                cursor.execute(
                    "SELECT COUNT(*) FROM documents WHERE corpus_id = %s",
                    (built.corpus_id,),
                )
                documents = int(cursor.fetchone()[0])
                cursor.execute(
                    "SELECT COUNT(*) FROM chunks "
                    "INNER JOIN documents ON documents.id = chunks.document_id "
                    "WHERE documents.corpus_id = %s AND chunks.vector_256 IS NULL",
                    (built.corpus_id,),
                )
                missing = int(cursor.fetchone()[0])
        finally:
            conn.close()
        self.assertEqual(documents, 2)
        self.assertEqual(missing, 0)


if __name__ == "__main__":
    unittest.main()
