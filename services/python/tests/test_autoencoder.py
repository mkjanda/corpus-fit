"""Tests for autoencoder training, 256-d projection, and MariaDB write-back."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from corpusfit import EMBEDDING_DIM, MANIFOLD_DIM  # noqa: E402
from corpusfit.autoencoder import Autoencoder  # noqa: E402
from corpusfit.fit import (  # noqa: E402
    FitError,
    fit_corpus,
    load_chunk_vectors,
    parse_vector,
    write_vector_256,
)
from corpusfit.ingest import connect  # noqa: E402
from corpusfit.pca import PCAProjection  # noqa: E402
from corpusfit.project import encoder_path, project_vectors  # noqa: E402


def _synthetic_vectors(count: int = 12, seed: int = 7) -> np.ndarray:
    """Build a small set of 1500-d rows that lie near a low-rank cluster.

    The autoencoder should reconstruct these more accurately after training
    than a randomly initialised network does.
    """
    rng = np.random.default_rng(seed)
    basis = rng.normal(size=(8, EMBEDDING_DIM))
    coeffs = rng.normal(size=(count, 8))
    noise = 0.01 * rng.normal(size=(count, EMBEDDING_DIM))
    vectors = coeffs @ basis + noise
    # Qwen chunk embeddings are L2-normalised. Matching that scale keeps the
    # reconstruction-loss SGD step from overflowing on 1500-d rows.
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return vectors / norms


class AutoencoderShapeTests(unittest.TestCase):
    def test_encoder_maps_1500d_to_256d(self) -> None:
        model = Autoencoder(rng=np.random.default_rng(0))
        vectors = _synthetic_vectors(4)
        encoded = model.encode(vectors)
        self.assertEqual(encoded.shape, (4, MANIFOLD_DIM))

    def test_hidden_widths_follow_readme_architecture(self) -> None:
        model = Autoencoder(rng=np.random.default_rng(0))
        widths = [weight.shape for weight in model.weights]
        self.assertEqual(
            widths,
            [
                (EMBEDDING_DIM, 1024),
                (1024, 512),
                (512, MANIFOLD_DIM),
                (MANIFOLD_DIM, 512),
                (512, 1024),
                (1024, EMBEDDING_DIM),
            ],
        )
        self.assertEqual(model.bottleneck_index, 3)


class AutoencoderTrainTests(unittest.TestCase):
    def test_reconstruction_loss_falls_during_training(self) -> None:
        vectors = _synthetic_vectors(16)
        model = Autoencoder(rng=np.random.default_rng(0))
        before = model.reconstruction_loss(vectors)
        after = model.train(vectors, epochs=8, lr=1e-3, batch_size=8)
        self.assertLess(after, before)

    def test_discard_decoder_keeps_encode_and_blocks_reconstruct(self) -> None:
        vectors = _synthetic_vectors(3)
        model = Autoencoder(rng=np.random.default_rng(0))
        model.train(vectors, epochs=2, batch_size=3)
        model.discard_decoder()
        encoded = model.encode(vectors)
        self.assertEqual(encoded.shape, (3, MANIFOLD_DIM))
        with self.assertRaises(RuntimeError):
            model.reconstruct(vectors)
        self.assertTrue(model.decoder_discarded)
        self.assertIsNone(model.weights[model.bottleneck_index])

    def test_saved_encoder_round_trip_matches_projection(self) -> None:
        vectors = _synthetic_vectors(5)
        model = Autoencoder(rng=np.random.default_rng(0))
        model.train(vectors, epochs=3, batch_size=5)
        expected = model.encode(vectors)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "collection.npz"
            model.discard_decoder()
            model.save_encoder(path)
            loaded = Autoencoder.load_encoder(path)
            np.testing.assert_allclose(loaded.encode(vectors), expected)
            projected = project_vectors(path, vectors)
            np.testing.assert_allclose(projected, expected)
            with self.assertRaises(RuntimeError):
                loaded.reconstruct(vectors)
            with np.load(path) as saved:
                self.assertEqual(
                    sorted(saved.files),
                    ["b0", "b1", "b2", "bottleneck_relu", "normalize_input", "w0", "w1", "w2"],
                )
                self.assertTrue(bool(saved["bottleneck_relu"]))
                self.assertFalse(bool(saved["normalize_input"]))

    def test_checkpoint_round_trip_keeps_decoder_for_finetune(self) -> None:
        vectors = _synthetic_vectors(6)
        model = Autoencoder(rng=np.random.default_rng(0))
        model.train(vectors, epochs=3, batch_size=6)
        expected = model.encode(vectors)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "collection.train.npz"
            model.save_checkpoint(path)
            loaded = Autoencoder.load_checkpoint(path)
            self.assertFalse(loaded.decoder_discarded)
            np.testing.assert_allclose(loaded.encode(vectors), expected)
            loaded.train(vectors, epochs=2, batch_size=6)


class VectorParseTests(unittest.TestCase):
    def test_parse_json_text_and_bytes(self) -> None:
        values = [0.25] * EMBEDDING_DIM
        text = json.dumps(values)
        from_text = parse_vector(text, EMBEDDING_DIM)
        from_bytes = parse_vector(text.encode("utf-8"), EMBEDDING_DIM)
        np.testing.assert_allclose(from_text, values)
        np.testing.assert_allclose(from_bytes, values)

    def test_parse_rejects_wrong_width(self) -> None:
        with self.assertRaises(FitError):
            parse_vector([0.0] * 10, EMBEDDING_DIM)


class DatabaseWriteBackTests(unittest.TestCase):
    def test_load_reads_vector_1500_for_one_corpus(self) -> None:
        raw = json.dumps([0.1] * EMBEDDING_DIM)
        cursor = MagicMock()
        cursor.fetchall.return_value = [(11, raw), (12, raw.encode("utf-8"))]
        conn = MagicMock()
        conn.cursor.return_value.__enter__.return_value = cursor
        conn.cursor.return_value.__exit__.return_value = False
        conn.corpusfit_paramstyle = "qmark"

        chunk_ids, vectors = load_chunk_vectors(conn, corpus_id=4)
        self.assertEqual(chunk_ids, [11, 12])
        self.assertEqual(vectors.shape, (2, EMBEDDING_DIM))
        sql = cursor.execute.call_args.args[0]
        self.assertIn("VEC_ToText(chunks.vector_1500)", sql)
        self.assertIn("documents.corpus_id", sql)
        self.assertEqual(cursor.execute.call_args.args[1][0], 4)
        self.assertEqual(cursor.execute.call_args.args[1][1], 0)

    def test_write_updates_vector_256_with_vec_fromtext(self) -> None:
        cursor = MagicMock()
        conn = MagicMock()
        conn.cursor.return_value.__enter__.return_value = cursor
        conn.cursor.return_value.__exit__.return_value = False
        conn.corpusfit_paramstyle = "format"
        projected = np.vstack(
            [np.linspace(0.0, 1.0, MANIFOLD_DIM), np.linspace(1.0, 0.0, MANIFOLD_DIM)]
        )
        write_vector_256(conn, [21, 22], projected)
        self.assertEqual(cursor.executemany.call_count, 1)
        sql, batch_params = cursor.executemany.call_args_list[0].args
        self.assertIn("UPDATE chunks SET vector_256 = VEC_FromText(%s)", sql)
        self.assertIn("WHERE id = %s", sql)
        self.assertEqual(len(batch_params), 2)
        stored = json.loads(batch_params[0][0])
        self.assertEqual(len(stored), MANIFOLD_DIM)
        self.assertEqual(batch_params[0][1], 21)

    def test_fit_corpus_trains_projects_and_writes(self) -> None:
        vectors = _synthetic_vectors(6)
        rows = [(100 + i, json.dumps(row.tolist())) for i, row in enumerate(vectors)]
        cursor = MagicMock()
        cursor.fetchall.return_value = rows
        conn = MagicMock()
        conn.cursor.return_value.__enter__.return_value = cursor
        conn.cursor.return_value.__exit__.return_value = False
        conn.corpusfit_paramstyle = "qmark"

        with tempfile.TemporaryDirectory() as tmp:
            result = fit_corpus(
                9,
                connection=conn,
                encoder_root=Path(tmp),
            )
            encoder_file = encoder_path(Path(tmp), "9")
            self.assertTrue(encoder_file.is_file())
            self.assertEqual(result.corpus_id, 9)
            self.assertEqual(result.chunk_count, 6)
            self.assertTrue(np.isfinite(result.reconstruction_loss))
            loaded = PCAProjection.load_encoder(encoder_file)
            self.assertEqual(loaded.input_dim, EMBEDDING_DIM)
            self.assertEqual(loaded.bottleneck_dim, MANIFOLD_DIM)

        update_rows = [
            row
            for call in cursor.executemany.call_args_list
            if str(call.args[0]).startswith("UPDATE chunks SET vector_256")
            for row in call.args[1]
        ]
        self.assertEqual(len(update_rows), 6)
        first_payload = json.loads(update_rows[0][0])
        self.assertEqual(len(first_payload), MANIFOLD_DIM)
        conn.commit.assert_called()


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
class LiveDatabaseFitTests(unittest.TestCase):
    def test_fit_writes_256d_vectors_when_chunks_exist(self) -> None:
        conn = connect()
        try:
            with conn.cursor() as cursor:
                cursor.execute(
                    "SELECT COUNT(*) FROM chunks WHERE vector_1500 IS NOT NULL"
                )
                count = int(cursor.fetchone()[0])
        finally:
            conn.close()
        if count == 0:
            self.skipTest("chunks table has no vector_1500 rows")
        from corpusfit.fit import fit_collections

        results = fit_collections()
        self.assertGreaterEqual(len(results), 1)
        conn = connect()
        try:
            with conn.cursor() as cursor:
                cursor.execute(
                    "SELECT COUNT(*) FROM chunks "
                    "WHERE vector_1500 IS NOT NULL AND vector_256 IS NULL"
                )
                missing = int(cursor.fetchone()[0])
        finally:
            conn.close()
        self.assertEqual(missing, 0)


if __name__ == "__main__":
    unittest.main()
