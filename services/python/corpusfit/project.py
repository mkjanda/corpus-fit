"""Project full embeddings through a saved collection projection.

``{corpus_id}.npz`` holds a mean-centered PCA projection, or a legacy
autoencoder for collections that have not been refit. The path helpers for
legacy training checkpoints and 32-d stepdowns remain for those collections.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from corpusfit import COARSE_DIM
from corpusfit.autoencoder import Autoencoder
from corpusfit.device import select_device
from corpusfit.pca import PCAProjection, is_pca_file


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


def stepdown_encoder_path(
    root: Path,
    collection_id: str,
    dim: int = COARSE_DIM,
) -> Path:
    """Return the staged stepdown encoder path (e.g. ``{corpus_id}.32.npz``)."""
    encoder = encoder_path(root, collection_id)
    return encoder.with_name(f"{encoder.stem}.{int(dim)}.npz")


def stepdown_checkpoint_path(
    root: Path,
    collection_id: str,
    dim: int = COARSE_DIM,
) -> Path:
    """Return the staged stepdown checkpoint path (e.g. ``{corpus_id}.32.train.npz``)."""
    encoder = encoder_path(root, collection_id)
    return encoder.with_name(f"{encoder.stem}.{int(dim)}.train.npz")


def encoder_input_dim(encoder_file: Path) -> int:
    """Return the input dimension expected by ``encoder_file``."""
    encoder_file = Path(encoder_file)
    if not encoder_file.exists():
        raise FileNotFoundError(f"no encoder at {encoder_file}")
    with np.load(encoder_file) as data:
        if "w0" not in data.files:
            raise ValueError(f"encoder archive {encoder_file} is missing w0")
        return int(data["w0"].shape[0])


def encoder_output_dim(encoder_file: Path) -> int:
    """Return the bottleneck output dimension produced by ``encoder_file``."""
    encoder_file = Path(encoder_file)
    if not encoder_file.exists():
        raise FileNotFoundError(f"no encoder at {encoder_file}")
    with np.load(encoder_file) as data:
        layer_indices = sorted(
            int(key[1:])
            for key in data.files
            if key.startswith("w") and key[1:].isdigit()
        )
        if not layer_indices:
            raise ValueError(f"encoder archive {encoder_file} contains no weight matrices")
        return int(data[f"w{layer_indices[-1]}"].shape[1])


def encoder_is_pca(encoder_file: Path) -> bool:
    """Return True for a PCA projection and False for a legacy autoencoder."""
    encoder_file = Path(encoder_file)
    if not encoder_file.exists():
        raise FileNotFoundError(f"no encoder at {encoder_file}")
    return is_pca_file(encoder_file)


def load_encoder(encoder_file: Path) -> PCAProjection | Autoencoder:
    """Load a saved PCA projection or legacy autoencoder."""
    encoder_file = Path(encoder_file)
    if encoder_is_pca(encoder_file):
        return PCAProjection.load_encoder(encoder_file)
    return Autoencoder.load_encoder(encoder_file)


def project_vectors(encoder_file: Path, vectors: np.ndarray) -> np.ndarray:
    """Load a saved encoder and map ``vectors`` to the encoder's bottleneck dim.

    ``vectors`` may be a single row or a matrix of shape ``(N, D)`` matching
    the saved encoder's input dimension. Works for both 256-d encoders
    (``{corpus_id}.npz``) and 32-d stepdown encoders (``{corpus_id}.32.npz``).
    """
    encoder_file = Path(encoder_file)
    if not encoder_file.exists():
        raise FileNotFoundError(f"no encoder at {encoder_file}")
    model = load_encoder(encoder_file)
    if isinstance(model, Autoencoder):
        select_device(log=True)
    matrix = np.asarray(vectors, dtype=np.float64)
    if matrix.ndim == 1:
        matrix = matrix.reshape(1, -1)
    if matrix.ndim != 2 or matrix.shape[1] != model.input_dim:
        raise ValueError(f"expected vectors of shape (N, {model.input_dim})")
    projected = model.encode(matrix)
    if projected.shape[1] != model.bottleneck_dim:
        raise RuntimeError(
            f"encoder output is not {model.bottleneck_dim}-dimensional"
        )
    return projected
