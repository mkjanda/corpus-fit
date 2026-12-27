"""Embedding provider selection and deterministic stub fallback.

Provider selection order (when ``CORPUSFIT_EMBED_PROVIDER`` is unset or ``auto``):
1. Voyage AI (``voyage-4-large`` by default) when ``VOYAGE_API_KEY`` is set.
2. Local Qwen on Ollama (``127.0.0.1:11434``) when reachable.
3. Deterministic unit-vector stubs so local pipeline checks can still run.
"""

from __future__ import annotations

import hashlib
import os
from typing import Callable, Sequence

import numpy as np

from corpusfit import EMBEDDING_DIM
from corpusfit.envfile import env_setting
from corpusfit.qwen_embed import (
    EmbeddingError,
    embed_batch_size as qwen_embed_batch_size,
    embed_texts as qwen_embed_texts,
    qwen_model,
    qwen_reachable,
)
from corpusfit.voyage_embed import (
    VoyageEmbeddingError,
    embed_texts as voyage_embed_texts,
    voyage_batch_size,
    voyage_configured,
    voyage_info,
    voyage_model,
    voyage_output_dimension,
)

_VALID_PROVIDERS = frozenset({"auto", "voyage", "qwen", "stub"})


def embed_provider_override() -> str:
    """Return normalized ``CORPUSFIT_EMBED_PROVIDER`` (default ``'auto'``)."""
    raw = env_setting("CORPUSFIT_EMBED_PROVIDER", "auto").strip().lower()
    if not raw or raw not in _VALID_PROVIDERS:
        return "auto"
    return raw


def voyage_active() -> bool:
    """Return True when Voyage AI should be used for embeddings."""
    override = embed_provider_override()
    if override == "voyage":
        return True
    if override in {"qwen", "stub"}:
        return False
    return voyage_configured()


def resolve_embedding_provider(
    *,
    qwen_is_reachable: Callable[[], bool] | bool | None = None,
) -> str:
    """Resolve the active embedding provider: ``'voyage'``, ``'qwen'``, or ``'stub'``."""
    override = embed_provider_override()
    if override == "voyage":
        return "voyage"
    if override == "stub":
        return "stub"
    if override == "auto" and voyage_configured():
        return "voyage"
    if callable(qwen_is_reachable):
        reachable = bool(qwen_is_reachable())
    elif isinstance(qwen_is_reachable, bool):
        reachable = qwen_is_reachable
    else:
        reachable = qwen_reachable()
    return "qwen" if reachable else "stub"


def active_embedding_info(
    *,
    qwen_is_reachable: Callable[[], bool] | bool | None = None,
) -> dict[str, object]:
    """Return provider, model, dimension, and safe Voyage metadata."""
    provider = resolve_embedding_provider(qwen_is_reachable=qwen_is_reachable)
    voyage = voyage_info()
    if provider == "voyage":
        model = voyage_model()
        dim = voyage_output_dimension(model)
        return {
            "provider": "voyage",
            "model": model,
            "dim": dim,
            "stub": False,
            "voyage": voyage,
        }
    if provider == "qwen":
        return {
            "provider": "qwen",
            "model": qwen_model(),
            "dim": EMBEDDING_DIM,
            "stub": False,
            "voyage": voyage,
        }
    return {
        "provider": "stub",
        "model": "stub",
        "dim": EMBEDDING_DIM,
        "stub": True,
        "voyage": voyage,
    }


def active_embed_batch_size() -> int:
    """Return chunk persistence / request batch size for the active embed provider."""
    if voyage_active():
        return voyage_batch_size()
    return qwen_embed_batch_size()


def active_embed_texts(
    texts: Sequence[str],
    *,
    input_type: str | None = "document",
    on_batch: Callable[[int, int], None] | None = None,
    on_chunk: Callable[[int, int], None] | None = None,
) -> list[list[float]]:
    """Embed ``texts`` using the configured real provider (Voyage or local Qwen)."""
    if not texts:
        return []
    override = embed_provider_override()
    if override == "stub":
        matrix, _stub = stub_embed_texts(list(texts), on_chunk=on_chunk)
        if on_batch is not None:
            on_batch(len(texts), len(texts))
        return matrix.tolist()
    if voyage_active():
        return voyage_embed_texts(
            texts,
            input_type=input_type,
            on_batch=on_batch,
            on_chunk=on_chunk,
        )
    return qwen_embed_texts(texts, on_batch=on_batch, on_chunk=on_chunk)


def embedding_model_configured() -> bool:
    return voyage_active() or bool(os.environ.get("EMBEDDING_API_URL"))


def stub_embed_one(text: str, dim: int = EMBEDDING_DIM) -> np.ndarray:
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    seed = int.from_bytes(digest[:8], "little", signed=False)
    rng = np.random.default_rng(seed)
    vector = rng.standard_normal(dim).astype(np.float64)
    norm = np.linalg.norm(vector)
    if norm == 0:
        return vector
    return vector / norm


def stub_embed_texts(
    texts: Sequence[str],
    *,
    dim: int = EMBEDDING_DIM,
    on_chunk: Callable[[int, int], None] | None = None,
) -> tuple[np.ndarray, bool]:
    """Return deterministic unit vectors and ``True`` (stub flag)."""
    if not texts:
        return np.empty((0, dim), dtype=np.float64), True
    total = len(texts)
    rows: list[np.ndarray] = []
    for index, text in enumerate(texts, start=1):
        rows.append(stub_embed_one(str(text), dim=dim))
        if on_chunk is not None:
            on_chunk(index, total)
    return np.vstack(rows), True


def embed_texts(
    texts: Sequence[str],
    *,
    input_type: str | None = "document",
    on_chunk: Callable[[int, int], None] | None = None,
    on_batch: Callable[[int, int], None] | None = None,
) -> tuple[np.ndarray, bool]:
    """Return ``(N, D)`` vectors and whether the stub path was used."""
    if voyage_active():
        if not texts:
            dim = voyage_output_dimension()
            return np.empty((0, dim), dtype=np.float64), False
        vectors = voyage_embed_texts(
            texts,
            input_type=input_type,
            on_batch=on_batch,
            on_chunk=on_chunk,
        )
        return np.asarray(vectors, dtype=np.float64), False
    if os.environ.get("EMBEDDING_API_URL"):
        # Fail closed rather than silently substituting stub vectors when a
        # legacy third-party model URL is present without a client.
        raise RuntimeError(
            "EMBEDDING_API_URL is set, but the third-party embedding client "
            "is not implemented in this skeleton."
        )
    return stub_embed_texts(texts, on_chunk=on_chunk)


__all__ = [
    "EmbeddingError",
    "VoyageEmbeddingError",
    "active_embed_batch_size",
    "active_embed_texts",
    "active_embedding_info",
    "embed_provider_override",
    "embed_texts",
    "embedding_model_configured",
    "resolve_embedding_provider",
    "stub_embed_one",
    "stub_embed_texts",
    "voyage_active",
]
