"""Mean-centered PCA projection from full embeddings to 256 dimensions.

A vector ``x`` is projected as ``(x - mean) @ components``. The result is
stored unnormalized in ``chunks.vector_256``; retrieval compares it by cosine.

``n`` centered rows span at most ``n - 1`` directions, so a corpus with fewer
than 257 chunks (or rank-deficient data) fills only the leading columns and
leaves the rest at zero.
"""

from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from corpusfit import MANIFOLD_DIM

PCA_MARKER = "pca_mean"
_BLOCK = 4096
_RANK_TOLERANCE = 1e-12


def _as_rows(vectors: np.ndarray, width: int | None = None) -> np.ndarray:
    matrix = np.asarray(vectors, dtype=np.float64)
    if matrix.ndim == 1:
        matrix = matrix.reshape(1, -1)
    if matrix.ndim != 2 or matrix.shape[0] < 1 or matrix.shape[1] < 1:
        raise ValueError("vectors must be a non-empty matrix")
    if width is not None and matrix.shape[1] != width:
        raise ValueError(f"expected vectors of shape (N, {width})")
    return matrix


def is_pca_file(path: Path) -> bool:
    """Return True when ``path`` holds a saved PCA projection."""
    with np.load(path) as data:
        return PCA_MARKER in data.files


@dataclass
class PCAProjection:
    """A fitted ``input_dim -> output_dim`` mean-centered PCA projection."""

    mean: np.ndarray
    components: np.ndarray
    fitted_components: int
    sample_count: int = 0
    # Variance carried by each fitted component and across all directions.
    component_variance: np.ndarray | None = None
    total_variance: float | None = None

    @property
    def input_dim(self) -> int:
        return int(self.components.shape[0])

    @property
    def bottleneck_dim(self) -> int:
        return int(self.components.shape[1])

    @property
    def explained_variance_ratio(self) -> float | None:
        if self.component_variance is None or not self.total_variance:
            return None
        return float(min(1.0, self.component_variance.sum() / self.total_variance))

    @classmethod
    def fit(cls, vectors: np.ndarray, output_dim: int = MANIFOLD_DIM) -> "PCAProjection":
        data = _as_rows(vectors)
        n, dim = data.shape
        # Accumulate offsets from one row so identical rows leave no residue.
        anchor = data[0]
        offset = np.zeros(dim, dtype=np.float64)
        for start in range(0, n, _BLOCK):
            block = data[start : start + _BLOCK]
            if not np.all(np.isfinite(block)):
                raise ValueError("vectors contain NaN or infinite values")
            offset += (block - anchor).sum(axis=0)
        mean = anchor + offset / n

        components = np.zeros((dim, output_dim), dtype=np.float64)
        limit = max(0, min(output_dim, dim, n - 1))
        if limit == 0:
            return cls(mean, components, 0, n, np.zeros(0), 0.0)

        if n >= dim:
            gram = np.zeros((dim, dim), dtype=np.float64)
            for start in range(0, n, _BLOCK):
                block = data[start : start + _BLOCK] - mean
                gram += block.T @ block
            values, vectors_eig = np.linalg.eigh(gram)
            centered = None
        else:
            centered = data - mean
            values, vectors_eig = np.linalg.eigh(centered @ centered.T)
        values = np.clip(values[::-1], 0.0, None)
        vectors_eig = vectors_eig[:, ::-1]

        total = float(values.sum())
        keep = 0
        if total > n * float(mean @ mean) * _RANK_TOLERANCE:
            keep = int(np.count_nonzero(values[:limit] > values[0] * _RANK_TOLERANCE))
        if keep:
            basis = vectors_eig[:, :keep]
            if centered is not None:
                basis = centered.T @ basis
                basis /= np.linalg.norm(basis, axis=0, keepdims=True)
            pivots = np.argmax(np.abs(basis), axis=0)
            signs = np.where(basis[pivots, np.arange(keep)] < 0, -1.0, 1.0)
            components[:, :keep] = basis * signs
        return cls(mean, components, keep, n, values[:keep] / n, total / n)

    def encode(self, vectors: np.ndarray, batch_size: int = _BLOCK) -> np.ndarray:
        data = _as_rows(vectors, self.input_dim)
        out = np.zeros((data.shape[0], self.bottleneck_dim), dtype=np.float64)
        k = self.fitted_components
        if k:
            basis = self.components[:, :k]
            for start in range(0, data.shape[0], batch_size):
                out[start : start + batch_size, :k] = (
                    data[start : start + batch_size] - self.mean
                ) @ basis
        return out

    def reconstruction_loss(self, vectors: np.ndarray, batch_size: int = _BLOCK) -> float:
        """Per-element mean squared error of reconstructing ``vectors``."""
        data = _as_rows(vectors, self.input_dim)
        k = self.fitted_components
        basis = self.components[:, :k]
        residual = 0.0
        for start in range(0, data.shape[0], batch_size):
            block = data[start : start + batch_size] - self.mean
            energy = float(np.einsum("ij,ij->", block, block))
            codes = block @ basis
            residual += max(0.0, energy - float(np.einsum("ij,ij->", codes, codes)))
        return residual / data.size

    def same_as(self, other: object) -> bool:
        return (
            isinstance(other, PCAProjection)
            and np.array_equal(self.mean, other.mean)
            and np.array_equal(self.components, other.components)
        )

    def save_encoder(self, path: Path) -> None:
        """Atomically replace ``path`` with this projection."""
        path = Path(path)
        if path.suffix != ".npz":
            path = path.with_name(path.name + ".npz")
        path.parent.mkdir(parents=True, exist_ok=True)
        handle, tmp_name = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
        try:
            with os.fdopen(handle, "wb") as tmp:
                np.savez(
                    tmp,
                    w0=self.components,
                    pca_mean=self.mean,
                    pca_fitted_components=np.array(self.fitted_components, dtype=np.int64),
                    pca_sample_count=np.array(self.sample_count, dtype=np.int64),
                )
            os.chmod(tmp_name, 0o644)
            os.replace(tmp_name, path)
        except BaseException:
            Path(tmp_name).unlink(missing_ok=True)
            raise

    @classmethod
    def load_encoder(cls, path: Path) -> "PCAProjection":
        with np.load(path) as data:
            if PCA_MARKER not in data.files or "w0" not in data.files:
                raise ValueError(f"{path} is not a PCA projection")
            mean = np.array(data[PCA_MARKER], dtype=np.float64)
            components = np.array(data["w0"], dtype=np.float64)
            fitted = int(np.asarray(data["pca_fitted_components"]).item())
            samples = int(np.asarray(data["pca_sample_count"]).item())
        if (
            components.ndim != 2
            or mean.shape != (components.shape[0],)
            or not 0 <= fitted <= components.shape[1]
        ):
            raise ValueError(f"PCA projection {path} has inconsistent shapes")
        return cls(mean, components, fitted, samples)
