"""Embed text with the local Qwen server. Never leaves this machine."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Sequence
from urllib.parse import urlparse

from corpusfit import EMBEDDING_DIM
from corpusfit.envfile import env_setting

QWEN_BASE_URL = "http://127.0.0.1:11434"
QWEN_EMBED_PATH = "/v1/embeddings"
DEFAULT_MODEL = "qwen3-embedding:latest"
_ALLOWED_HOSTS = {"127.0.0.1", "localhost"}
_BATCH_SIZE = 8
_TIMEOUT_SECONDS = 180


class EmbeddingError(RuntimeError):
    """Raised when local Qwen embeddings cannot be produced."""


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: ANN001
        raise EmbeddingError(f"refusing redirect from local Qwen to {newurl}")


def qwen_model() -> str:
    """Return the embedding model. Chat models are not used here."""
    return env_setting("QWEN_EMBED_MODEL", DEFAULT_MODEL)


def embed_url() -> str:
    url = QWEN_BASE_URL.rstrip("/") + QWEN_EMBED_PATH
    _assert_local_url(url)
    return url


def embed_texts(texts: Sequence[str]) -> list[list[float]]:
    """Return one 1500-d vector per input string from local Qwen."""
    if not texts:
        return []
    vectors: list[list[float]] = []
    batch: list[str] = []
    for text in texts:
        batch.append(text)
        if len(batch) >= _BATCH_SIZE:
            vectors.extend(_embed_batch(batch))
            batch = []
    if batch:
        vectors.extend(_embed_batch(batch))
    if len(vectors) != len(texts):
        raise EmbeddingError("Qwen returned a different number of vectors than inputs")
    return vectors


def qwen_reachable() -> bool:
    try:
        _request_json("GET", QWEN_BASE_URL.rstrip("/") + "/api/tags", None)
        return True
    except EmbeddingError:
        return False


def _embed_batch(texts: Sequence[str]) -> list[list[float]]:
    payload = {
        "model": qwen_model(),
        "input": list(texts),
        "dimensions": EMBEDDING_DIM,
    }
    try:
        data = _request_json("POST", embed_url(), payload)
        return _vectors_from_openai_payload(data, expected=len(texts))
    except EmbeddingError:
        if len(texts) == 1:
            return [_embed_native(texts[0])]
        vectors: list[list[float]] = []
        for text in texts:
            vectors.extend(_embed_batch([text]))
        return vectors


def _embed_native(text: str) -> list[float]:
    payload = {"model": qwen_model(), "input": text, "dimensions": EMBEDDING_DIM}
    data = _request_json("POST", QWEN_BASE_URL.rstrip("/") + "/api/embed", payload)
    embeddings = data.get("embeddings")
    if not isinstance(embeddings, list) or not embeddings:
        raise EmbeddingError("Qwen /api/embed returned no embeddings")
    return _fit_dimension(embeddings[0])


def _vectors_from_openai_payload(data: dict, expected: int) -> list[list[float]]:
    rows = data.get("data")
    if not isinstance(rows, list) or len(rows) != expected:
        raise EmbeddingError("Qwen /v1/embeddings returned an unexpected payload")
    ordered = sorted(rows, key=lambda row: int(row.get("index", 0)))
    vectors = []
    for row in ordered:
        embedding = row.get("embedding")
        if not isinstance(embedding, list):
            raise EmbeddingError("Qwen embedding row is missing a vector")
        vectors.append(_fit_dimension(embedding))
    return vectors


def _fit_dimension(vector: Sequence[float]) -> list[float]:
    values = [float(value) for value in vector]
    if len(values) == EMBEDDING_DIM:
        return values
    if len(values) > EMBEDDING_DIM:
        # Qwen3-Embedding is Matryoshka: a prefix is a valid smaller embedding.
        return values[:EMBEDDING_DIM]
    raise EmbeddingError(
        f"Qwen embedding has {len(values)} dimensions; expected {EMBEDDING_DIM}"
    )


def _request_json(method: str, url: str, payload: dict | None) -> dict:
    _assert_local_url(url)
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=body,
        method=method,
        headers={"Content-Type": "application/json", "Accept": "application/json"},
    )
    opener = urllib.request.build_opener(_NoRedirect)
    try:
        with opener.open(request, timeout=_TIMEOUT_SECONDS) as response:
            final_url = response.geturl()
            _assert_local_url(final_url)
            raw = response.read().decode("utf-8")
    except EmbeddingError:
        raise
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise EmbeddingError(f"Qwen HTTP {exc.code} for {url}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise EmbeddingError(f"Qwen is not reachable at {QWEN_BASE_URL}: {exc}") from exc
    try:
        parsed = json.loads(raw) if raw else {}
    except json.JSONDecodeError as exc:
        raise EmbeddingError("Qwen returned non-JSON output") from exc
    if not isinstance(parsed, dict):
        raise EmbeddingError("Qwen returned a non-object JSON payload")
    return parsed


def _assert_local_url(url: str) -> None:
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    if parsed.scheme not in {"http", "https"} or host not in _ALLOWED_HOSTS:
        raise EmbeddingError(f"refusing to send embedding data to non-local host: {url}")
    port = parsed.port if parsed.port is not None else (443 if parsed.scheme == "https" else 80)
    if port != 11434:
        raise EmbeddingError(f"refusing Qwen URL with unexpected port: {url}")
