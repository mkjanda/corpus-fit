"""Project 1500-d embeddings through a trained collection encoder.

The encoder file holds only the maps 1500 → 1024 → 512 → 256. Projection
therefore never reconstructs the original embedding; it only produces the
256-d coordinates that ``chunks.vector_256`` stores for nearest-neighbor
search.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from corpusfit import MANIFOLD_DIM
from corpusfit.autoencoder import Autoencoder
from corpusfit.device import select_device


def encoder_path(root: Path, collection_id: str) -> Path:
    """Return the ``.npz`` path for one collection under ``root``.

    Collection ids come from HTTP callers or from a numeric corpus id. Any
    character that is not alphanumeric, ``-``, or ``_`` is replaced so the
    path stays inside the encoder directory.
    """
    safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in collection_id)
    return Path(root) / f"{safe}.npz"


def checkpoint_path(root: Path, collection_id: str) -> Path:
    """Return the trainable checkpoint path that sits beside the encoder file."""
    encoder = encoder_path(root, collection_id)
    return encoder.with_name(f"{encoder.stem}.train.npz")


def encoder_input_dim(encoder_file: Path) -> int:
    """Return the full embedding dimension expected by ``encoder_file``."""
    encoder_file = Path(encoder_file)
    if not encoder_file.exists():
        raise FileNotFoundError(f"no encoder at {encoder_file}")
    with np.load(encoder_file) as data:
        if "w0" not in data.files:
            raise ValueError(f"encoder archive {encoder_file} is missing w0")
        return int(data["w0"].shape[0])


def project_vectors(encoder_file: Path, vectors: np.ndarray) -> np.ndarray:
    """Load a saved encoder and map ``vectors`` from full embedding dim to 256-d.

    ``vectors`` may be a single row or a matrix of shape ``(N, D)`` matching
    the saved encoder's input dimension. The returned array always has shape
    ``(N, 256)``.
    """
    encoder_file = Path(encoder_file)
    if not encoder_file.exists():
        raise FileNotFoundError(f"no encoder at {encoder_file}")
    select_device(log=True)
    model = Autoencoder.load_encoder(encoder_file)
    matrix = np.asarray(vectors, dtype=np.float64)
    if matrix.ndim == 1:
        matrix = matrix.reshape(1, -1)
    if matrix.ndim != 2 or matrix.shape[1] != model.input_dim:
        raise ValueError(f"expected vectors of shape (N, {model.input_dim})")
    projected = model.encode(matrix)
    if projected.shape[1] != MANIFOLD_DIM:
        raise RuntimeError("encoder output is not 256-dimensional")
    return projected
