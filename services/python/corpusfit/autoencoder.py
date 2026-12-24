"""Bottleneck autoencoder: 1500 → 1024 → 512 → 256 → 512 → 1024 → 1500."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from corpusfit import EMBEDDING_DIM, HIDDEN_DIMS, MANIFOLD_DIM


def _relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, 0.0)


def _relu_grad(x: np.ndarray) -> np.ndarray:
    return (x > 0).astype(x.dtype)


class Autoencoder:
    def __init__(self, rng: np.random.Generator | None = None) -> None:
        rng = rng or np.random.default_rng(0)
        dims = [EMBEDDING_DIM, *HIDDEN_DIMS, MANIFOLD_DIM, *reversed(HIDDEN_DIMS), EMBEDDING_DIM]
        self.weights: list[np.ndarray] = []
        self.biases: list[np.ndarray] = []
        for fan_in, fan_out in zip(dims, dims[1:]):
            scale = np.sqrt(2.0 / fan_in)
            self.weights.append(rng.normal(0.0, scale, size=(fan_in, fan_out)))
            self.biases.append(np.zeros(fan_out, dtype=np.float64))
        self.bottleneck_index = 3  # after 1500→1024→512→256

    def _forward(self, x: np.ndarray) -> tuple[list[np.ndarray], list[np.ndarray]]:
        activations = [x]
        preacts: list[np.ndarray] = []
        hidden = x
        last = len(self.weights) - 1
        for i, (weight, bias) in enumerate(zip(self.weights, self.biases)):
            z = hidden @ weight + bias
            preacts.append(z)
            hidden = z if i == last else _relu(z)
            activations.append(hidden)
        return activations, preacts

    def encode(self, x: np.ndarray) -> np.ndarray:
        hidden = x
        for i in range(self.bottleneck_index):
            hidden = _relu(hidden @ self.weights[i] + self.biases[i])
        return hidden

    def reconstruct(self, x: np.ndarray) -> np.ndarray:
        activations, _ = self._forward(x)
        return activations[-1]

    def train(
        self,
        vectors: np.ndarray,
        epochs: int = 25,
        lr: float = 1e-3,
        batch_size: int = 32,
    ) -> float:
        if vectors.ndim != 2 or vectors.shape[1] != EMBEDDING_DIM:
            raise ValueError(f"expected vectors of shape (N, {EMBEDDING_DIM})")
        n = vectors.shape[0]
        if n == 0:
            raise ValueError("no vectors to train on")
        rng = np.random.default_rng(1)
        last_loss = 0.0
        for _ in range(epochs):
            order = rng.permutation(n)
            epoch_loss = 0.0
            for start in range(0, n, batch_size):
                batch = vectors[order[start : start + batch_size]]
                activations, preacts = self._forward(batch)
                recon = activations[-1]
                error = recon - batch
                epoch_loss += float(np.mean(error ** 2)) * batch.shape[0]
                grad = (2.0 / batch.shape[0]) * error
                for i in reversed(range(len(self.weights))):
                    dw = activations[i].T @ grad
                    db = grad.sum(axis=0)
                    if i > 0:
                        grad = (grad @ self.weights[i].T) * _relu_grad(preacts[i - 1])
                    self.weights[i] -= lr * dw
                    self.biases[i] -= lr * db
            last_loss = epoch_loss / n
        return last_loss

    def save_encoder(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {}
        for i in range(self.bottleneck_index):
            payload[f"w{i}"] = self.weights[i]
            payload[f"b{i}"] = self.biases[i]
        np.savez(path, **payload)

    @classmethod
    def load_encoder(cls, path: Path) -> "Autoencoder":
        model = cls()
        data = np.load(path)
        for i in range(model.bottleneck_index):
            model.weights[i] = data[f"w{i}"]
            model.biases[i] = data[f"b{i}"]
        return model
