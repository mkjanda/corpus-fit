"""Project 1500-d embeddings through a trained collection encoder."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from corpusfit import MANIFOLD_DIM
from corpusfit.autoencoder import Autoencoder


def encoder_path(root: Path, collection_id: str) -> Path:
    safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in collection_id)
    return root / f"{safe}.npz"


def project_vectors(encoder_file: Path, vectors: np.ndarray) -> np.ndarray:
    if not encoder_file.exists():
        raise FileNotFoundError(f"no encoder at {encoder_file}")
    model = Autoencoder.load_encoder(encoder_file)
    projected = model.encode(vectors)
    if projected.shape[1] != MANIFOLD_DIM:
        raise RuntimeError("encoder output is not 256-dimensional")
    return projected
