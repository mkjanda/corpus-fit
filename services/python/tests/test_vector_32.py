"""Tests for staged 256 -> 32 stepdown autoencoder, backfill CLI, and pipeline wiring."""

from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from corpusfit import (  # noqa: E402
    COARSE_DIM,
    EMBEDDING_DIM,
    MANIFOLD_DIM,
    STEPDOWN_32_HIDDEN_DIMS,
)
from corpusfit.autoencoder import Autoencoder, hidden_dims_for_input  # noqa: E402
from corpusfit.fit import (  # noqa: E402
    FitError,
    fine_tune_corpus,
    fine_tune_vector_32_corpus,
    fit_collections,
    fit_corpus,
    fit_vector_32_corpus,
    load_chunk_vectors,
    load_chunk_vectors_256,
    main as fit_main,
    make_stepdown_32_autoencoder,
    verify_vector_256_corpus,
    write_vector_32,
)
from corpusfit.ingest import IngestResult  # noqa: E402
from corpusfit.pipeline import build_collection, increment_collection  # noqa: E402
from corpusfit.project import (  # noqa: E402
    checkpoint_path,
    encoder_input_dim,
    encoder_output_dim,
    encoder_path,
    project_vectors,
    stepdown_checkpoint_path,
    stepdown_encoder_path,
)


def _synthetic_256(count: int = 24, seed: int = 11, scale: float = 1.0) -> np.ndarray:
    """Create non-negative unnormalized 256-d vectors mimicking ReLU bottleneck outputs."""
    rng = np.random.default_rng(seed)
    basis = rng.normal(size=(8, MANIFOLD_DIM))
    coeffs = rng.normal(size=(count, 8))
    raw = np.maximum(coeffs @ basis + 0.05 * rng.normal(size=(count, MANIFOLD_DIM)), 0.0)
    # Give each row a distinct magnitude to exercise input L2-normalization.
    magnitudes = rng.uniform(0.5, 12.0, size=(count, 1)) * scale
    norms = np.maximum(np.linalg.norm(raw, axis=1, keepdims=True), 1e-12)
    return (raw / norms) * magnitudes


def _synthetic_full(count: int = 10, dim: int = EMBEDDING_DIM, seed: int = 5) -> np.ndarray:
    rng = np.random.default_rng(seed)
    basis = rng.normal(size=(6, dim))
    coeffs = rng.normal(size=(count, 6))
    vectors = coeffs @ basis + 0.01 * rng.normal(size=(count, dim))
    norms = np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
    return vectors / norms


class StepdownAutoencoderTests(unittest.TestCase):
    def test_stepdown_architecture_and_training_reduce_loss(self) -> None:
        self.assertEqual(
            hidden_dims_for_input(MANIFOLD_DIM, COARSE_DIM),
            STEPDOWN_32_HIDDEN_DIMS,
        )
        model = make_stepdown_32_autoencoder(rng=np.random.default_rng(0), device="cpu")
        self.assertEqual(model.encoder_dims, (256, 128, 64, 32))
        self.assertFalse(model.bottleneck_relu)
        self.assertTrue(model.normalize_input)
        self.assertEqual(
            [w.shape for w in model.numpy_weights()],
            [(256, 128), (128, 64), (64, 32), (32, 64), (64, 128), (128, 256)],
        )

        vectors = _synthetic_256(32, seed=4)
        before = model.reconstruction_loss(vectors)
        after = model.train(vectors, epochs=12, lr=1e-2, batch_size=8)
        self.assertLess(after, before)

        encoded = model.encode(vectors)
        self.assertEqual(encoded.shape, (32, COARSE_DIM))
        # Linear signed bottleneck must not be clamped to >= 0.
        self.assertTrue(np.any(encoded < 0.0))
        self.assertTrue(np.any(encoded > 0.0))

    def test_normalize_input_is_scale_invariant_and_handles_zero_rows(self) -> None:
        model = make_stepdown_32_autoencoder(rng=np.random.default_rng(2), device="cpu")
        vectors = _synthetic_256(8, seed=9)
        original_copy = vectors.copy()
        scaled = vectors * 7.5
        out_a = model.encode(vectors)
        out_b = model.encode(scaled)
        np.testing.assert_allclose(out_a, out_b, rtol=1e-12, atol=1e-12)
        # Caller's input array must not be mutated.
        np.testing.assert_array_equal(vectors, original_copy)

        zero_row = np.zeros((1, MANIFOLD_DIM), dtype=np.float64)
        zero_out = model.encode(zero_row)
        self.assertEqual(zero_out.shape, (1, COARSE_DIM))
        self.assertTrue(np.all(np.isfinite(zero_out)))

    def test_linear_bottleneck_backprop_matches_finite_differences(self) -> None:
        rng = np.random.default_rng(42)
        model = Autoencoder(
            rng=rng,
            device="cpu",
            input_dim=8,
            bottleneck_dim=3,
            hidden_dims=(5,),
            bottleneck_relu=False,
            normalize_input=True,
        )
        batch = np.abs(rng.normal(size=(4, 8))) + 0.1
        target = model._prepare_inputs(batch)

        activations, preacts = model._forward(target)
        recon = activations[-1]
        error = recon - target
        # Gradient of mean((recon - target)^2) = (2 / (B * D)) * error
        grad = (2.0 / (target.shape[0] * target.shape[1])) * error
        grads_w = [None] * len(model.weights)
        for i in reversed(range(len(model.weights))):
            weight, _bias = model._layer(i)
            grads_w[i] = activations[i].T @ grad
            if i > 0:
                grad = grad @ weight.T
                if model._layer_has_relu(i - 1):
                    grad = grad * (preacts[i - 1] > 0).astype(np.float64)

        eps = 1e-6
        # Check gradient through the linear bottleneck layer (index 1) and decoder (index 2).
        for layer_idx in (0, 1, 2):
            w = model.weights[layer_idx]
            for r in range(min(2, w.shape[0])):
                for c in range(min(2, w.shape[1])):
                    orig = w[r, c]
                    w[r, c] = orig + eps
                    loss_plus = model.reconstruction_loss(batch)
                    w[r, c] = orig - eps
                    loss_minus = model.reconstruction_loss(batch)
                    w[r, c] = orig
                    num_grad = (loss_plus - loss_minus) / (2 * eps)
                    self.assertAlmostEqual(grads_w[layer_idx][r, c], num_grad, places=6)

    def test_stepdown_save_load_and_legacy_npz_backwards_compatibility(self) -> None:
        vectors = _synthetic_256(10, seed=13)
        model = make_stepdown_32_autoencoder(rng=np.random.default_rng(1), device="cpu")
        model.train(vectors, epochs=3, batch_size=5)
        expected = model.encode(vectors)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            enc_file = stepdown_encoder_path(root, "42")
            chk_file = stepdown_checkpoint_path(root, "42")
            self.assertEqual(enc_file.name, "42.32.npz")
            self.assertEqual(chk_file.name, "42.32.train.npz")

            model.save_checkpoint(chk_file)
            loaded_chk = Autoencoder.load_checkpoint(chk_file, device="cpu")
            self.assertEqual(loaded_chk.encoder_dims, (256, 128, 64, 32))
            self.assertFalse(loaded_chk.bottleneck_relu)
            self.assertTrue(loaded_chk.normalize_input)
            np.testing.assert_allclose(loaded_chk.encode(vectors), expected)

            model.discard_decoder()
            model.save_encoder(enc_file)
            self.assertEqual(encoder_input_dim(enc_file), MANIFOLD_DIM)
            self.assertEqual(encoder_output_dim(enc_file), COARSE_DIM)

            loaded_enc = Autoencoder.load_encoder(enc_file, device="cpu")
            self.assertFalse(loaded_enc.bottleneck_relu)
            self.assertTrue(loaded_enc.normalize_input)
            self.assertEqual(loaded_enc.bottleneck_dim, COARSE_DIM)
            np.testing.assert_allclose(loaded_enc.encode(vectors), expected)
            np.testing.assert_allclose(project_vectors(enc_file, vectors), expected)

            # Legacy .npz without bottleneck_relu / normalize_input keys must load
            # with backwards-compatible defaults (True, False).
            legacy_file = root / "legacy.npz"
            legacy_model = Autoencoder(rng=np.random.default_rng(0), device="cpu")
            legacy_payload = {}
            for i in range(legacy_model.bottleneck_index):
                w, b = legacy_model._layer(i)
                legacy_payload[f"w{i}"] = w
                legacy_payload[f"b{i}"] = b
            np.savez(legacy_file, **legacy_payload)

            loaded_legacy = Autoencoder.load_encoder(legacy_file, device="cpu")
            self.assertEqual(loaded_legacy.encoder_dims, (1500, 1024, 512, 256))
            self.assertTrue(loaded_legacy.bottleneck_relu)
            self.assertFalse(loaded_legacy.normalize_input)

    def test_train_accumulates_loss_once_per_epoch_without_per_batch_mean_square(self) -> None:
        model = make_stepdown_32_autoencoder(rng=np.random.default_rng(0), device="cpu")
        vectors = _synthetic_256(12, seed=2)
        with (
            patch.object(
                model.compute, "mean_square", side_effect=AssertionError("per-batch sync called")
            ),
            patch.object(
                model.compute, "scalar_to_float", wraps=model.compute.scalar_to_float
            ) as sync_spy,
        ):
            loss = model.train(vectors, epochs=3, batch_size=4)
        self.assertTrue(np.isfinite(loss))
        # Exactly one host scalar sync per epoch (3 epochs, 9 mini-batches).
        self.assertEqual(sync_spy.call_count, 3)


class KeysetPaginationAndBatchWriteTests(unittest.TestCase):
    def test_keyset_pagination_streams_multiple_pages(self) -> None:
        vecs = _synthetic_256(5, seed=7)
        page1 = [(10, json.dumps(vecs[0].tolist())), (11, json.dumps(vecs[1].tolist()))]
        page2 = [(15, json.dumps(vecs[2].tolist())), (19, json.dumps(vecs[3].tolist()))]
        page3 = [(25, json.dumps(vecs[4].tolist()))]

        cursor = MagicMock()
        cursor.fetchall.side_effect = [page1, page2, page3]
        conn = MagicMock()
        conn.cursor.return_value.__enter__.return_value = cursor
        conn.cursor.return_value.__exit__.return_value = False
        conn.corpusfit_paramstyle = "qmark"

        ids, matrix = load_chunk_vectors_256(conn, corpus_id=3, page_size=2)
        self.assertEqual(ids, [10, 11, 15, 19, 25])
        self.assertEqual(matrix.shape, (5, MANIFOLD_DIM))
        self.assertEqual(
            [call.args[1] for call in cursor.execute.call_args_list],
            [(3, 0, 2), (3, 11, 2), (3, 19, 2)],
        )

    def test_keyset_pagination_for_load_chunk_vectors(self) -> None:
        vecs = _synthetic_full(3, dim=EMBEDDING_DIM, seed=8)
        page1 = [(1, json.dumps(vecs[0].tolist())), (2, json.dumps(vecs[1].tolist()))]
        page2 = [(5, json.dumps(vecs[2].tolist()))]

        cursor = MagicMock()
        cursor.fetchall.side_effect = [page1, page2]
        conn = MagicMock()
        conn.cursor.return_value.__enter__.return_value = cursor
        conn.cursor.return_value.__exit__.return_value = False
        conn.corpusfit_paramstyle = "format"

        ids, matrix = load_chunk_vectors(conn, corpus_id=9, page_size=2)
        self.assertEqual(ids, [1, 2, 5])
        self.assertEqual(matrix.shape, (3, EMBEDDING_DIM))
        self.assertEqual(
            [call.args[1] for call in cursor.execute.call_args_list],
            [(9, 0, 2), (9, 2, 2)],
        )

    def test_write_vector_32_uses_batched_executemany_and_periodic_commits(self) -> None:
        cursor = MagicMock()
        conn = MagicMock()
        conn.cursor.return_value.__enter__.return_value = cursor
        conn.cursor.return_value.__exit__.return_value = False
        conn.corpusfit_paramstyle = "format"

        projected = np.linspace(-1.0, 1.0, 5 * COARSE_DIM).reshape(5, COARSE_DIM)
        write_vector_32(conn, [101, 102, 103, 104, 105], projected, commit_every=2)
        self.assertEqual(cursor.executemany.call_count, 3)
        self.assertEqual(conn.commit.call_count, 2)
        sql, first_batch = cursor.executemany.call_args_list[0].args
        self.assertIn("UPDATE chunks SET vector_32 = VEC_FromText(%s)", sql)
        self.assertEqual(len(first_batch), 2)
        self.assertEqual(len(json.loads(first_batch[0][0])), COARSE_DIM)
        self.assertEqual(first_batch[0][1], 101)


class BackfillAndVerifyTests(unittest.TestCase):
    def test_fit_vector_32_backfills_without_touching_vector_256(self) -> None:
        vecs_256 = _synthetic_256(8, seed=15)
        rows = [(50 + i, json.dumps(row.tolist())) for i, row in enumerate(vecs_256)]
        cursor = MagicMock()
        cursor.fetchone.return_value = (0,)  # 0 missing vector_256
        cursor.fetchall.return_value = rows
        conn = MagicMock()
        conn.cursor.return_value.__enter__.return_value = cursor
        conn.cursor.return_value.__exit__.return_value = False
        conn.corpusfit_paramstyle = "qmark"

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            result = fit_vector_32_corpus(
                6,
                connection=conn,
                epochs=4,
                batch_size=4,
                encoder_root=root,
            )
            self.assertEqual(result.corpus_id, 6)
            self.assertEqual(result.stage, "32")
            self.assertEqual(result.chunk_count, 8)
            self.assertTrue(stepdown_encoder_path(root, "6").is_file())
            self.assertTrue(stepdown_checkpoint_path(root, "6").is_file())
            # 256-d encoder file should not have been created or modified.
            self.assertFalse(encoder_path(root, "6").exists())

        all_exec_sql = [str(call.args[0]) for call in cursor.execute.call_args_list]
        all_many_sql = [str(call.args[0]) for call in cursor.executemany.call_args_list]
        self.assertTrue(any("ADD COLUMN IF NOT EXISTS vector_32 VECTOR(32)" in s for s in all_exec_sql))
        self.assertFalse(any("SET vector_256" in s for s in all_exec_sql + all_many_sql))
        written_32 = [
            row
            for call in cursor.executemany.call_args_list
            if str(call.args[0]).startswith("UPDATE chunks SET vector_32")
            for row in call.args[1]
        ]
        self.assertEqual(len(written_32), 8)
        self.assertEqual(len(json.loads(written_32[0][0])), COARSE_DIM)

    def test_fit_vector_32_fails_clearly_when_chunks_missing_vector_256(self) -> None:
        cursor = MagicMock()
        cursor.fetchone.return_value = (4,)  # 4 chunks missing vector_256
        conn = MagicMock()
        conn.cursor.return_value.__enter__.return_value = cursor
        conn.cursor.return_value.__exit__.return_value = False
        conn.corpusfit_paramstyle = "qmark"

        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FitError) as raised:
                fit_vector_32_corpus(6, connection=conn, encoder_root=Path(tmp))
        self.assertIn("4 chunk(s) missing vector_256", str(raised.exception))
        cursor.executemany.assert_not_called()

    def test_fine_tune_vector_32_resumes_and_falls_back_when_missing(self) -> None:
        old_256 = _synthetic_256(6, seed=1)
        new_256 = _synthetic_256(3, seed=2)

        cursor = MagicMock()
        cursor.fetchone.return_value = (0,)
        conn = MagicMock()
        conn.cursor.return_value.__enter__.return_value = cursor
        conn.cursor.return_value.__exit__.return_value = False
        conn.corpusfit_paramstyle = "qmark"

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # First call without existing .32.npz falls back cleanly to fit_vector_32_corpus.
            cursor.fetchall.return_value = [
                (10 + i, json.dumps(row.tolist())) for i, row in enumerate(old_256)
            ]
            first = fine_tune_vector_32_corpus(
                11, connection=conn, epochs=2, batch_size=6, encoder_root=root
            )
            self.assertEqual(first.chunk_count, 6)
            self.assertTrue(stepdown_encoder_path(root, "11").is_file())

            # Second call with 3 new chunks fine-tunes from saved .32.train.npz.
            cursor.executemany.reset_mock()
            cursor.fetchall.return_value = [
                (10 + i, json.dumps(row.tolist()), 0) for i, row in enumerate(old_256)
            ] + [
                (20 + i, json.dumps(row.tolist()), 1) for i, row in enumerate(new_256)
            ]
            second = fine_tune_vector_32_corpus(
                11, connection=conn, epochs=3, batch_size=4, encoder_root=root
            )
            self.assertEqual(second.chunk_count, 9)
            self.assertEqual(second.new_chunk_count, 3)
            self.assertGreaterEqual(second.replay_count, 1)
            written_32 = [
                row
                for call in cursor.executemany.call_args_list
                if str(call.args[0]).startswith("UPDATE chunks SET vector_32")
                for row in call.args[1]
            ]
            self.assertEqual(len(written_32), 9)

    def test_fit_corpus_and_fine_tune_corpus_with_include_vector_32(self) -> None:
        old_full = _synthetic_full(6, dim=EMBEDDING_DIM, seed=31)
        new_full = _synthetic_full(3, dim=EMBEDDING_DIM, seed=32)

        cursor = MagicMock()
        cursor.fetchall.return_value = [
            (100 + i, json.dumps(row.tolist())) for i, row in enumerate(old_full)
        ]
        conn = MagicMock()
        conn.cursor.return_value.__enter__.return_value = cursor
        conn.cursor.return_value.__exit__.return_value = False
        conn.corpusfit_paramstyle = "qmark"

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            res = fit_corpus(
                5,
                connection=conn,
                epochs=2,
                batch_size=6,
                encoder_root=root,
                include_vector_32=True,
            )
            self.assertEqual(res.stage, "both")
            self.assertIsNotNone(res.vector_32_loss)
            self.assertEqual(res.vector_32_encoder_path, stepdown_encoder_path(root, "5"))
            self.assertTrue(encoder_path(root, "5").is_file())
            self.assertTrue(stepdown_encoder_path(root, "5").is_file())

            writes_256 = [
                row
                for call in cursor.executemany.call_args_list
                if str(call.args[0]).startswith("UPDATE chunks SET vector_256")
                for row in call.args[1]
            ]
            writes_32 = [
                row
                for call in cursor.executemany.call_args_list
                if str(call.args[0]).startswith("UPDATE chunks SET vector_32")
                for row in call.args[1]
            ]
            self.assertEqual(len(writes_256), 6)
            self.assertEqual(len(writes_32), 6)

            # Incremental fine-tune with include_vector_32=True updates both columns.
            cursor.executemany.reset_mock()
            cursor.fetchall.return_value = [
                (100 + i, json.dumps(row.tolist()), 0) for i, row in enumerate(old_full)
            ] + [
                (200 + i, json.dumps(row.tolist()), 1) for i, row in enumerate(new_full)
            ]
            ft = fine_tune_corpus(
                5,
                connection=conn,
                epochs=2,
                batch_size=6,
                encoder_root=root,
                include_vector_32=True,
            )
            self.assertEqual(ft.stage, "both")
            self.assertIsNotNone(ft.vector_32_loss)
            ft_writes_256 = [
                row
                for call in cursor.executemany.call_args_list
                if str(call.args[0]).startswith("UPDATE chunks SET vector_256")
                for row in call.args[1]
            ]
            ft_writes_32 = [
                row
                for call in cursor.executemany.call_args_list
                if str(call.args[0]).startswith("UPDATE chunks SET vector_32")
                for row in call.args[1]
            ]
            self.assertEqual(len(ft_writes_256), 9)
            self.assertEqual(len(ft_writes_32), 9)

    def test_verify_vector_256_detects_match_mismatch_and_missing_encoder(self) -> None:
        full_vecs = _synthetic_full(4, dim=EMBEDDING_DIM, seed=99)
        model = Autoencoder(rng=np.random.default_rng(0), device="cpu")
        model.train(full_vecs, epochs=2, batch_size=4)
        model.discard_decoder()
        # Simulate MariaDB VECTOR(256) float32 storage precision.
        stored_256 = model.encode(full_vecs).astype(np.float32).astype(np.float64)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Case 1: missing encoder file
            cursor = MagicMock()
            cursor.fetchone.return_value = (0,)
            conn = MagicMock()
            conn.cursor.return_value.__enter__.return_value = cursor
            conn.cursor.return_value.__exit__.return_value = False
            conn.corpusfit_paramstyle = "qmark"

            missing = verify_vector_256_corpus(7, connection=conn, encoder_root=root)
            self.assertFalse(missing.encoder_exists)
            self.assertFalse(missing.matches)

            # Case 2: matching encoder file
            enc_file = encoder_path(root, "7")
            model.save_encoder(enc_file)
            cursor.fetchall.return_value = [
                (i + 1, json.dumps(f.tolist()), json.dumps(v.tolist()))
                for i, (f, v) in enumerate(zip(full_vecs, stored_256))
            ]
            matched = verify_vector_256_corpus(7, connection=conn, encoder_root=root)
            self.assertTrue(matched.encoder_exists)
            self.assertTrue(matched.matches)
            self.assertEqual(matched.sampled_count, 4)
            self.assertLess(matched.max_abs_diff, 1e-4)
            self.assertGreater(matched.min_cosine, 0.99999)

            # Case 3: mismatched stored vector_256
            different_model = Autoencoder(rng=np.random.default_rng(123), device="cpu")
            different_model.discard_decoder()
            wrong_256 = different_model.encode(full_vecs)
            cursor.fetchall.return_value = [
                (i + 1, json.dumps(f.tolist()), json.dumps(v.tolist()))
                for i, (f, v) in enumerate(zip(full_vecs, wrong_256))
            ]
            mismatched = verify_vector_256_corpus(7, connection=conn, encoder_root=root)
            self.assertTrue(mismatched.encoder_exists)
            self.assertFalse(mismatched.matches)

    def test_cli_stage_flags_and_verify_256(self) -> None:
        vecs_256 = _synthetic_256(6, seed=19)
        rows = [(1 + i, json.dumps(row.tolist())) for i, row in enumerate(vecs_256)]
        cursor = MagicMock()
        cursor.fetchone.return_value = (0,)
        cursor.fetchall.return_value = rows
        conn = MagicMock()
        conn.cursor.return_value.__enter__.return_value = cursor
        conn.cursor.return_value.__exit__.return_value = False
        conn.corpusfit_paramstyle = "qmark"

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stdout = io.StringIO()
            with (
                patch("corpusfit.fit.connect", return_value=conn),
                redirect_stdout(stdout),
            ):
                code = fit_main(
                    [
                        "--corpus-id",
                        "3",
                        "--stage",
                        "32",
                        "--epochs",
                        "2",
                        "--batch-size",
                        "6",
                        "--encoder-dir",
                        str(root),
                    ]
                )
            self.assertEqual(code, 0)
            self.assertIn("stage=32", stdout.getvalue())
            self.assertTrue(stepdown_encoder_path(root, "3").is_file())

            # Read-only --verify-256 without --stage returns exit code 3 when encoder missing.
            stdout_verify = io.StringIO()
            with (
                patch("corpusfit.fit.connect", return_value=conn),
                redirect_stdout(stdout_verify),
            ):
                verify_code = fit_main(
                    [
                        "--corpus-id",
                        "3",
                        "--verify-256",
                        "--encoder-dir",
                        str(root),
                    ]
                )
            self.assertEqual(verify_code, 3)
            self.assertIn("status=MISMATCH", stdout_verify.getvalue())

    def test_fit_collections_dispatches_all_stages(self) -> None:
        conn = MagicMock()
        with (
            patch("corpusfit.fit.fit_vector_32_corpus") as fit32,
            patch("corpusfit.fit.fit_corpus") as fit256,
        ):
            fit_collections([1], connection=conn, stage="32")
            fit32.assert_called_once()
            fit256.assert_not_called()

            fit32.reset_mock()
            fit_collections([1], connection=conn, stage="256")
            fit256.assert_called_once()
            self.assertFalse(fit256.call_args.kwargs["include_vector_32"])

            fit256.reset_mock()
            fit_collections([1], connection=conn, stage="both")
            fit256.assert_called_once()
            self.assertTrue(fit256.call_args.kwargs["include_vector_32"])


class PipelineVector32IntegrationTests(unittest.TestCase):
    def test_build_and_increment_wire_include_vector_32_and_schema_guard(self) -> None:
        conn = MagicMock()
        events: list[dict] = []

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            doc = root / "doc.md"
            doc.write_text("# Title\n\nBody paragraph.\n", encoding="utf-8")

            with (
                patch("corpusfit.pipeline.connect", return_value=conn),
                patch("corpusfit.pipeline.ensure_document_page_count"),
                patch("corpusfit.pipeline.ensure_chunks_vector_full"),
                patch("corpusfit.pipeline.ensure_chunks_vector_32") as ensure_32,
                patch("corpusfit.embed.voyage_configured", return_value=False),
                patch("corpusfit.pipeline.qwen_reachable", return_value=False),
                patch("corpusfit.pipeline.measure_files") as measure,
                patch("corpusfit.pipeline.load_cleaned_markdown", return_value=("doc.md", "# Title\n\nBody.\n")),
                patch("corpusfit.pipeline.ingest_markdown") as ingest,
                patch("corpusfit.pipeline.fit_corpus") as fit_mock,
            ):
                measure.return_value = (
                    [type("Count", (), {"filename": "doc.md", "pages": 1, "detail": "1 page"})()],
                    1,
                )
                ingest.return_value = IngestResult(
                    corpus_id=14, document_id=1, filename="doc.md", chunk_count=4
                )

                def _fake_fit(corpus_id, *, connection=None, on_progress=None, include_vector_32=False):
                    self.assertTrue(include_vector_32)
                    if on_progress:
                        on_progress({"stage": "train", "epoch": 1, "epochs": 1, "loss": 0.1, "message": "e1"})
                        on_progress({"stage": "project", "message": "p256"})
                        on_progress({"stage": "train_32", "epoch": 1, "epochs": 1, "loss": 0.05, "message": "e32"})
                        on_progress({"stage": "project_32", "message": "p32"})
                    return type("Fit", (), {"chunk_count": 4, "reconstruction_loss": 0.1})()

                fit_mock.side_effect = _fake_fit
                build_collection([doc], session_id="sess-32", on_progress=events.append)
                ensure_32.assert_called_once_with(conn)

            # Progress percentages emitted during fit/project should stay monotonic.
            fit_percents = [
                e["percent"]
                for e in events
                if e.get("stage") in ("train", "project") and "percent" in e
            ]
            self.assertEqual(fit_percents, sorted(fit_percents))

            # Incremental training also enables include_vector_32=True and calls ensure_chunks_vector_32.
            encoder_path(root, "14").write_bytes(b"encoder")
            with (
                patch("corpusfit.pipeline.connect", return_value=conn),
                patch("corpusfit.pipeline.encoder_dir", return_value=root),
                patch("corpusfit.pipeline.corpus_session_id", return_value="sess-32"),
                patch("corpusfit.pipeline.corpus_stored_page_count", return_value=1),
                patch("corpusfit.pipeline.corpus_document_count", return_value=1),
                patch("corpusfit.pipeline.ensure_document_page_count"),
                patch("corpusfit.pipeline.ensure_chunks_vector_full"),
                patch("corpusfit.pipeline.ensure_chunks_vector_32") as ensure_32_inc,
                patch("corpusfit.embed.voyage_configured", return_value=False),
                patch("corpusfit.pipeline.qwen_reachable", return_value=False),
                patch("corpusfit.pipeline.measure_files") as measure_inc,
                patch("corpusfit.pipeline.load_cleaned_markdown", return_value=("doc.md", "# Title\n\nBody.\n")),
                patch("corpusfit.pipeline.ingest_markdown") as ingest_inc,
                patch("corpusfit.pipeline.fine_tune_corpus") as ft_mock,
            ):
                measure_inc.return_value = (
                    [type("Count", (), {"filename": "doc.md", "pages": 1, "detail": "1 page"})()],
                    1,
                )
                ingest_inc.return_value = IngestResult(
                    corpus_id=14, document_id=2, filename="doc.md", chunk_count=2
                )
                ft_mock.return_value = type(
                    "Fit", (), {"chunk_count": 6, "reconstruction_loss": 0.08, "encoder_changed": True}
                )()
                increment_collection([doc], corpus_id=14, session_id="sess-32")
                ensure_32_inc.assert_called_once_with(conn)
                self.assertTrue(ft_mock.call_args.kwargs["include_vector_32"])


if __name__ == "__main__":
    unittest.main()
