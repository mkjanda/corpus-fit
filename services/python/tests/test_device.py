"""Tests for CPU/GPU device selection and GPU use when a device is present."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from corpusfit import EMBEDDING_DIM, MANIFOLD_DIM  # noqa: E402
from corpusfit.autoencoder import Autoencoder  # noqa: E402
from corpusfit.device import (  # noqa: E402
    as_numpy,
    device_of,
    gpu_present,
    max_cosine_against_matrix,
    reset_device_cache,
    select_device,
)
from corpusfit.project import project_vectors  # noqa: E402
from corpusfit.retrieve import max_cosine_against_questions  # noqa: E402


def _synthetic_vectors(count: int = 8, seed: int = 11) -> np.ndarray:
    rng = np.random.default_rng(seed)
    basis = rng.normal(size=(8, EMBEDDING_DIM))
    coeffs = rng.normal(size=(count, 8))
    noise = 0.01 * rng.normal(size=(count, EMBEDDING_DIM))
    vectors = coeffs @ basis + noise
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return vectors / norms


class DeviceSelectionTests(unittest.TestCase):
    def setUp(self) -> None:
        reset_device_cache()

    def tearDown(self) -> None:
        reset_device_cache()

    def test_no_gpu_selects_cpu(self) -> None:
        if gpu_present():
            self.skipTest("a GPU is present; CUDA use is asserted separately")
        with patch.dict(os.environ, {"CORPUSFIT_DEVICE": "auto"}, clear=False):
            reset_device_cache()
            info = select_device()
        self.assertEqual(info.name, "cpu")
        self.assertEqual(info.backend, "numpy")
        self.assertFalse(info.is_cuda)

    def test_forced_cpu_path_stays_on_numpy(self) -> None:
        with patch.dict(os.environ, {"CORPUSFIT_DEVICE": "cpu"}, clear=False):
            reset_device_cache()
            info = select_device()
        self.assertEqual(info.name, "cpu")
        self.assertEqual(info.backend, "numpy")
        model = Autoencoder(rng=np.random.default_rng(0), device="cpu")
        self.assertEqual(model.device, "cpu")
        self.assertEqual(model.parameter_device, "cpu")
        self.assertIsInstance(model.weights[0], np.ndarray)
        vectors = _synthetic_vectors(4)
        encoded = model.encode(vectors)
        self.assertEqual(encoded.shape, (4, MANIFOLD_DIM))
        self.assertEqual(model.last_compute_device, "cpu")
        self.assertEqual(device_of(encoded), "cpu")

    def test_cuda_request_falls_back_when_no_gpu(self) -> None:
        if gpu_present():
            self.skipTest("a GPU is present")
        with patch.dict(os.environ, {"CORPUSFIT_DEVICE": "cuda"}, clear=False):
            reset_device_cache()
            info = select_device()
        self.assertEqual(info.name, "cpu")
        self.assertIn("CPU", info.reason)

    def test_cpu_train_and_project_run_without_a_gpu(self) -> None:
        vectors = _synthetic_vectors(6)
        with patch.dict(os.environ, {"CORPUSFIT_DEVICE": "cpu"}, clear=False):
            reset_device_cache()
            self._cpu_train_and_project(vectors)

    def _cpu_train_and_project(self, vectors: np.ndarray) -> None:
        model = Autoencoder(rng=np.random.default_rng(0), device="cpu")
        before = model.reconstruction_loss(vectors)
        after = model.train(vectors, epochs=3, batch_size=6)
        self.assertLess(after, before)
        self.assertEqual(model.device, "cpu")
        self.assertEqual(model.last_compute_device, "cpu")
        encoded = model.encode(vectors)
        self.assertEqual(encoded.shape, (6, MANIFOLD_DIM))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cpu.npz"
            model.discard_decoder()
            model.save_encoder(path)
            projected = project_vectors(path, vectors)
            np.testing.assert_allclose(projected, model.encode(vectors))
            self.assertEqual(projected.shape, (6, MANIFOLD_DIM))

    def test_cpu_cosine_matrix_path_matches_identical_rows(self) -> None:
        left = np.zeros(MANIFOLD_DIM, dtype=np.float64)
        left[0] = 1.0
        questions = np.vstack([left, np.roll(left, 1)])
        with patch.dict(os.environ, {"CORPUSFIT_DEVICE": "cpu"}, clear=False):
            reset_device_cache()
            score = max_cosine_against_questions(left, questions)
        self.assertAlmostEqual(score, 1.0)


@unittest.skipUnless(gpu_present(), "no GPU is present")
class GpuUtilizationTests(unittest.TestCase):
    def setUp(self) -> None:
        reset_device_cache()

    def tearDown(self) -> None:
        reset_device_cache()

    def test_auto_selection_chooses_cuda(self) -> None:
        with patch.dict(os.environ, {"CORPUSFIT_DEVICE": "auto"}, clear=False):
            reset_device_cache()
            info = select_device()
        self.assertEqual(info.name, "cuda")
        self.assertIn(info.backend, {"torch", "cupy"})
        self.assertTrue(info.is_cuda)

    def test_training_and_projection_run_on_the_gpu(self) -> None:
        with patch.dict(os.environ, {"CORPUSFIT_DEVICE": "auto"}, clear=False):
            reset_device_cache()
            model = Autoencoder(rng=np.random.default_rng(0))
        self.assertEqual(model.device, "cuda")
        self.assertEqual(model.parameter_device, "cuda")
        for weight in model.weights:
            self.assertIsNotNone(weight)
            self.assertEqual(device_of(weight), "cuda")
        for bias in model.biases:
            self.assertIsNotNone(bias)
            self.assertEqual(device_of(bias), "cuda")

        vectors = _synthetic_vectors(6)
        encoded = model.encode(vectors)
        self.assertEqual(encoded.shape, (6, MANIFOLD_DIM))
        self.assertEqual(model.last_compute_device, "cuda")
        self.assertEqual(device_of(encoded), "cpu")

        loss = model.train(vectors, epochs=2, batch_size=6)
        self.assertTrue(np.isfinite(loss))
        self.assertEqual(
            model.last_compute_device,
            "cuda",
            "training ran, but it did not stay on the GPU",
        )
        self.assertEqual(model.parameter_device, "cuda")
        for weight in model.weights:
            self.assertEqual(device_of(weight), "cuda")

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "gpu.npz"
            model.discard_decoder()
            model.save_encoder(path)
            loaded = Autoencoder.load_encoder(path)
            self.assertEqual(loaded.device, "cuda")
            self.assertEqual(loaded.parameter_device, "cuda")
            projected = project_vectors(path, vectors)
            self.assertEqual(projected.shape, (6, MANIFOLD_DIM))
            loaded_again = Autoencoder.load_encoder(path)
            projected_again = loaded_again.encode(vectors)
            self.assertEqual(
                loaded_again.last_compute_device,
                "cuda",
                "projection ran, but it did not stay on the GPU",
            )
            np.testing.assert_allclose(projected, projected_again)
            host_weight = as_numpy(loaded.weights[0])
            self.assertEqual(host_weight.shape, (EMBEDDING_DIM, 1024))

    def test_retrieval_matrix_work_runs_on_the_gpu(self) -> None:
        left = np.zeros(MANIFOLD_DIM, dtype=np.float64)
        left[0] = 1.0
        questions = np.vstack([left, np.roll(left, 1)])
        with patch.dict(os.environ, {"CORPUSFIT_DEVICE": "cpu"}, clear=False):
            reset_device_cache()
            cpu_score = max_cosine_against_questions(left, questions)
        with patch.dict(os.environ, {"CORPUSFIT_DEVICE": "auto"}, clear=False):
            reset_device_cache()
            gpu_matrix_score = max_cosine_against_matrix(left, questions)
            gpu_score = max_cosine_against_questions(left, questions)
        self.assertIsNotNone(
            gpu_matrix_score,
            "a GPU is present, but retrieval matrix work stayed on CPU",
        )
        self.assertAlmostEqual(cpu_score, gpu_score, places=6)


if __name__ == "__main__":
    unittest.main()
