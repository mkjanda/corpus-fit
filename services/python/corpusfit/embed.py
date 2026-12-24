"""Embedding helpers.

A third-party embedding model is the production path. Until that model is
configured, texts are mapped to deterministic unit vectors so the rest of the
pipeline can run locally. These stub vectors are not Britannica embeddings.
"""

from __future__ import annotations

import hashlib
import os

import numpy as np

from corpusfit import EMBEDDING_DIM


def embedding_model_configured() -> bool:
    return bool(os.environ.get("EMBEDDING_API_URL"))


def stub_embed_one(text: str, dim: int = EMBEDDING_DIM) -> np.ndarray:
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    seed = int.from_bytes(digest[:8], "little", signed=False)
    rng = np.random.default_rng(seed)
    vector = rng.standard_normal(dim).astype(np.float64)
    norm = np.linalg.norm(vector)
    if norm == 0:
        return vector
    return vector / norm


def embed_texts(texts: list[str]) -> tuple[np.ndarray, bool]:
    """Return (N, 1500) vectors and whether the stub path was used."""
    if embedding_model_configured():
        # Production wiring is left for a later change. Fail closed rather than
        # silently substituting stub vectors when a model URL is present.
        raise RuntimeError(
            "EMBEDDING_API_URL is set, but the third-party embedding client "
            "is not implemented in this skeleton."
        )
    matrix = np.vstack([stub_embed_one(text) for text in texts])
    return matrix, True
