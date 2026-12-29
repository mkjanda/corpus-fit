"""Embed text with the local Qwen server. Never leaves this machine."""

from __future__ import annotations

import json
import math
import urllib.error
import urllib.request
from typing import Callable, Sequence
from urllib.parse import urlparse

from corpusfit import EMBEDDING_DIM
from corpusfit.envfile import env_setting
from corpusfit.jobs import check_cancelled

QWEN_BASE_URL = "http://127.0.0.1:11434"
QWEN_EMBED_PATH = "/v1/embeddings"
DEFAULT_MODEL = "qwen3-embedding:latest"
_ALLOWED_HOSTS = {"127.0.0.1", "localhost"}
_BATCH_SIZE = 8
DEFAULT_TIMEOUT_SECONDS = 600.0
_TIMEOUT_SECONDS = DEFAULT_TIMEOUT_SECONDS
_PROBE_TIMEOUT_SECONDS = 10.0


class EmbeddingError(RuntimeError):
    """Raised when local Qwen embeddings cannot be produced."""


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: ANN001
        raise EmbeddingError(f"refusing redirect from local Qwen to {newurl}")


def qwen_model() -> str:
    """Return the embedding model. Chat models are not used here."""
    return env_setting("QWEN_EMBED_MODEL", DEFAULT_MODEL)


def embed_timeout_seconds() -> float | None:
    """Return per-request timeout for local Qwen embeddings (`None` = unlimited)."""
    raw = env_setting(
        "QWEN_EMBED_TIMEOUT_SECONDS",
        str(int(DEFAULT_TIMEOUT_SECONDS)),
    ).strip()
    if not raw:
        return DEFAULT_TIMEOUT_SECONDS
    if raw.lower() in {"0", "none", "off", "unlimited"}:
        return None
    try:
        value = float(raw)
    except ValueError:
        return DEFAULT_TIMEOUT_SECONDS
    if not math.isfinite(value) or value < 0:
        return DEFAULT_TIMEOUT_SECONDS
    if value == 0:
        return None
    return value


def embed_batch_size() -> int:
    """Return batch size for local Qwen embedding requests (default 8)."""
    raw = env_setting("QWEN_EMBED_BATCH_SIZE", str(_BATCH_SIZE)).strip()
    if not raw:
        return _BATCH_SIZE
    try:
        value = int(raw)
    except ValueError:
        return _BATCH_SIZE
    return max(1, value)


def embed_url() -> str:
    url = QWEN_BASE_URL.rstrip("/") + QWEN_EMBED_PATH
    _assert_local_url(url)
    return url


def embed_texts(
    texts: Sequence[str],
    *,
    on_batch: Callable[[int, int], None] | None = None,
    on_chunk: Callable[[int, int], None] | None = None,
) -> list[list[float]]:
    """Return one 1500-d vector per input string from local Qwen."""
    if not texts:
        return []
    total = len(texts)
    batch_limit = embed_batch_size()
    vectors: list[list[float]] = []
    batch: list[str] = []

    def _flush(items: Sequence[str]) -> None:
        base_done = len(vectors)
        reported_live = 0

        def _on_fallback_item() -> None:
            nonlocal reported_live
            reported_live += 1
            if on_chunk is not None:
                on_chunk(base_done + reported_live, total)

        batch_vectors = _embed_batch(items, on_single=_on_fallback_item if on_chunk else None)
        vectors.extend(batch_vectors)
        if on_chunk is not None and reported_live < len(batch_vectors):
            for idx in range(reported_live + 1, len(batch_vectors) + 1):
                on_chunk(base_done + idx, total)
        if on_batch is not None:
            on_batch(len(vectors), total)

    for text in texts:
        batch.append(text)
        if len(batch) >= batch_limit:
            _flush(batch)
            batch = []
    if batch:
        _flush(batch)
    if len(vectors) != total:
        raise EmbeddingError("Qwen returned a different number of vectors than inputs")
    return vectors


def qwen_reachable() -> bool:
    try:
        _request_json(
            "GET",
            QWEN_BASE_URL.rstrip("/") + "/api/tags",
            None,
            timeout_s=_PROBE_TIMEOUT_SECONDS,
        )
        return True
    except EmbeddingError:
        return False


def _embed_batch(
    texts: Sequence[str],
    *,
    on_single: Callable[[], None] | None = None,
) -> list[list[float]]:
    check_cancelled()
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
            if on_single is not None:
                on_single()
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


def _request_json(
    method: str,
    url: str,
    payload: dict | None,
    *,
    timeout_s: float | None = ...,  # type: ignore[assignment]
) -> dict:
    _assert_local_url(url)
    resolved_timeout = embed_timeout_seconds() if timeout_s is ... else timeout_s
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=body,
        method=method,
        headers={"Content-Type": "application/json", "Accept": "application/json"},
    )
    opener = urllib.request.build_opener(_NoRedirect)
    try:
        open_kwargs = {} if resolved_timeout is None else {"timeout": resolved_timeout}
        with opener.open(request, **open_kwargs) as response:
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
    except TimeoutError as exc:
        raise EmbeddingError(f"Qwen request timed out for {url}: {exc}") from exc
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
