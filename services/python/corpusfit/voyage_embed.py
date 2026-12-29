"""Embed text with Voyage AI's ``/v1/embeddings`` REST API.

Configuration is read from the process environment, then repo-root
``.env.local``, then ``.env`` via ``corpusfit.envfile.env_setting``.

Official Voyage AI REST contract (https://docs.voyageai.com/reference/embeddings-api):
- Endpoint: ``POST https://api.voyageai.com/v1/embeddings``
- Auth header: ``Authorization: Bearer <VOYAGE_API_KEY>``
- Active Voyage-large model: ``voyage-4-large`` (32,000-token context window,
  Matryoshka ``output_dimension`` in ``{256, 512, 1024 (default), 2048}``).
- Batch constraints: max 1,000 items per request; max total tokens per request
  is 120K for ``voyage-4-large`` / ``voyage-3-large``, 320K for ``voyage-4`` /
  ``voyage-3.5`` / ``voyage-2``, and 1M for ``voyage-4-lite`` / ``voyage-3.5-lite``.
- ``VOYAGE_PROJECT_NAME`` and ``VOYAGE_PROJECT_ID`` are metadata for status and
  logging only; Voyage AI scopes API keys to projects server-side and does not
  accept project HTTP headers on ``/v1/embeddings``.
"""

from __future__ import annotations

from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import json
import math
import time
import urllib.error
import urllib.request
from typing import Callable, Iterator, Sequence
from urllib.parse import urlparse

from corpusfit.chunk import count_tokens
from corpusfit.envfile import env_setting
from corpusfit.jobs import cancellable_sleep, check_cancelled
from corpusfit.qwen_embed import EmbeddingError

VOYAGE_API_URL = "https://api.voyageai.com/v1/embeddings"
DEFAULT_VOYAGE_MODEL = "voyage-4-large"
DEFAULT_VOYAGE_OUTPUT_DIMENSION = 1024
MATRYOSHKA_DIMENSIONS = frozenset({256, 512, 1024, 2048})
MATRYOSHKA_MODELS = frozenset(
    {
        "voyage-4-large",
        "voyage-4",
        "voyage-4-lite",
        "voyage-4-nano",
        "voyage-code-4",
        "voyage-3-large",
        "voyage-3.5",
        "voyage-3.5-lite",
        "voyage-code-3",
    }
)
_FIXED_MODEL_DIMENSIONS: dict[str, int] = {
    "voyage-large-2": 1536,
    "voyage-3-lite": 512,
    "voyage-3": 1024,
    "voyage-finance-2": 1024,
    "voyage-law-2": 1024,
    "voyage-multilingual-2": 1024,
    "voyage-large-2-instruct": 1024,
    "voyage-2": 1024,
}

MAX_ITEMS_PER_BATCH = 1000
DEFAULT_BATCH_SIZE = 128
# Hard per-request token limits documented by Voyage AI.
_MODEL_MAX_TOKENS_PER_BATCH: dict[str, int] = {
    "voyage-4-lite": 1_000_000,
    "voyage-3.5-lite": 1_000_000,
    "voyage-4": 320_000,
    "voyage-code-4": 320_000,
    "voyage-3.5": 320_000,
    "voyage-2": 320_000,
    "voyage-4-large": 120_000,
    "voyage-3-large": 120_000,
    "voyage-code-3": 120_000,
    "voyage-large-2-instruct": 120_000,
    "voyage-finance-2": 120_000,
    "voyage-multilingual-2": 120_000,
    "voyage-law-2": 120_000,
    "voyage-large-2": 120_000,
    "voyage-3": 120_000,
    "voyage-3-lite": 120_000,
}
_DEFAULT_MAX_TOKENS_PER_BATCH = 120_000
# Keep a 20% headroom below Voyage's hard token cap to absorb tokenizer
# differences and input_type prompt overhead across large corpora.
_TOKEN_BUDGET_SAFETY_FACTOR = 0.80
_PER_ITEM_PROMPT_OVERHEAD_TOKENS = 16

DEFAULT_TIMEOUT_SECONDS = 120.0
DEFAULT_MAX_RETRIES = 6
DEFAULT_INITIAL_BACKOFF_SECONDS = 1.0
MAX_BACKOFF_SECONDS = 60.0
MAX_RETRY_AFTER_SECONDS = 120.0
_RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})
_VALID_INPUT_TYPES = frozenset({"document", "query"})


class VoyageEmbeddingError(EmbeddingError):
    """Raised when Voyage AI embeddings cannot be produced."""


def voyage_api_key() -> str:
    """Return ``VOYAGE_API_KEY`` without ever logging or exposing it."""
    return env_setting("VOYAGE_API_KEY", "").strip()


def voyage_configured() -> bool:
    """Return True when ``VOYAGE_API_KEY`` is set in env or repo-root env files."""
    return bool(voyage_api_key())


def voyage_project_name() -> str:
    """Return optional ``VOYAGE_PROJECT_NAME`` metadata."""
    return env_setting("VOYAGE_PROJECT_NAME", "").strip()


def voyage_project_id() -> str:
    """Return optional ``VOYAGE_PROJECT_ID`` metadata."""
    return env_setting("VOYAGE_PROJECT_ID", "").strip()


def voyage_model() -> str:
    """Return the configured Voyage embedding model (default ``voyage-4-large``)."""
    configured = env_setting("VOYAGE_EMBED_MODEL", DEFAULT_VOYAGE_MODEL).strip()
    return configured or DEFAULT_VOYAGE_MODEL


def voyage_api_url() -> str:
    """Return the Voyage embeddings endpoint URL."""
    url = env_setting("VOYAGE_API_URL", VOYAGE_API_URL).strip() or VOYAGE_API_URL
    parsed = urlparse(url)
    if parsed.scheme not in {"https", "http"} or not parsed.netloc:
        raise VoyageEmbeddingError(f"invalid VOYAGE_API_URL: {url}")
    if parsed.scheme == "http" and (parsed.hostname or "").lower() not in {
        "127.0.0.1",
        "localhost",
    }:
        raise VoyageEmbeddingError(
            f"refusing insecure non-local HTTP VOYAGE_API_URL: {url}"
        )
    return url


def voyage_output_dimension(model: str | None = None) -> int:
    """Return the active output embedding dimension for ``model``.

    For ``voyage-4-large`` and other Matryoshka models, defaults to ``1024``
    and accepts ``VOYAGE_OUTPUT_DIMENSION`` in ``{256, 512, 1024, 2048}``.
    """
    resolved_model = (model or voyage_model()).strip() or DEFAULT_VOYAGE_MODEL
    raw = env_setting("VOYAGE_OUTPUT_DIMENSION", "").strip()
    if not raw:
        return _FIXED_MODEL_DIMENSIONS.get(
            resolved_model, DEFAULT_VOYAGE_OUTPUT_DIMENSION
        )
    try:
        dim = int(raw)
    except ValueError as exc:
        raise VoyageEmbeddingError(
            f"VOYAGE_OUTPUT_DIMENSION must be an integer; got {raw!r}"
        ) from exc
    if dim < 1:
        raise VoyageEmbeddingError(
            f"VOYAGE_OUTPUT_DIMENSION must be positive; got {dim}"
        )
    if resolved_model in MATRYOSHKA_MODELS and dim not in MATRYOSHKA_DIMENSIONS:
        allowed = ", ".join(str(v) for v in sorted(MATRYOSHKA_DIMENSIONS))
        raise VoyageEmbeddingError(
            f"Voyage model {resolved_model!r} supports output_dimension in "
            f"{{{allowed}}}; got {dim}"
        )
    fixed = _FIXED_MODEL_DIMENSIONS.get(resolved_model)
    if fixed is not None and dim != fixed:
        raise VoyageEmbeddingError(
            f"Voyage model {resolved_model!r} has a fixed output dimension of "
            f"{fixed}; cannot use VOYAGE_OUTPUT_DIMENSION={dim}"
        )
    return dim


def voyage_batch_size() -> int:
    """Return max items per Voyage embedding request (default 128, max 1000)."""
    raw = env_setting("VOYAGE_EMBED_BATCH_SIZE", str(DEFAULT_BATCH_SIZE)).strip()
    if not raw:
        return DEFAULT_BATCH_SIZE
    try:
        value = int(raw)
    except ValueError:
        return DEFAULT_BATCH_SIZE
    return max(1, min(MAX_ITEMS_PER_BATCH, value))


def voyage_max_tokens_per_batch(model: str | None = None) -> int:
    """Return a conservative per-request token budget for ``model``."""
    resolved_model = (model or voyage_model()).strip() or DEFAULT_VOYAGE_MODEL
    hard_limit = _MODEL_MAX_TOKENS_PER_BATCH.get(
        resolved_model, _DEFAULT_MAX_TOKENS_PER_BATCH
    )
    return max(1024, int(hard_limit * _TOKEN_BUDGET_SAFETY_FACTOR))


def voyage_timeout_seconds() -> float | None:
    """Return per-request timeout in seconds for Voyage API calls (`None` = unlimited)."""
    raw = env_setting(
        "VOYAGE_EMBED_TIMEOUT_SECONDS",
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


def voyage_max_retries() -> int:
    """Return max retries on 429/5xx/transient errors (default 6)."""
    raw = env_setting("VOYAGE_EMBED_MAX_RETRIES", str(DEFAULT_MAX_RETRIES)).strip()
    if not raw:
        return DEFAULT_MAX_RETRIES
    try:
        value = int(raw)
    except ValueError:
        return DEFAULT_MAX_RETRIES
    return max(0, value)


def voyage_info() -> dict[str, object]:
    """Return safe Voyage configuration metadata for health checks and logs.

    Never includes ``VOYAGE_API_KEY``.
    """
    model = voyage_model()
    try:
        dim: int | None = voyage_output_dimension(model)
    except VoyageEmbeddingError:
        dim = None
    return {
        "configured": voyage_configured(),
        "model": model,
        "output_dimension": dim,
        "project_name": voyage_project_name() or None,
        "project_id": voyage_project_id() or None,
    }


def _estimate_voyage_tokens(text: str) -> int:
    """Conservative upper-bound token estimate for batching against Voyage limits."""
    offline_tokens = count_tokens(text)
    char_estimate = (len(text) + 2) // 3
    return max(1, offline_tokens, char_estimate) + _PER_ITEM_PROMPT_OVERHEAD_TOKENS


def _iter_token_bounded_batches(
    texts: Sequence[str],
    *,
    max_items: int,
    max_tokens: int,
) -> Iterator[list[str]]:
    """Group ``texts`` into batches honoring both item-count and token-count caps."""
    item_cap = max(1, min(MAX_ITEMS_PER_BATCH, int(max_items)))
    token_cap = max(1, int(max_tokens))
    batch: list[str] = []
    batch_tokens = 0

    for text in texts:
        est = _estimate_voyage_tokens(text)
        if batch and (len(batch) >= item_cap or batch_tokens + est > token_cap):
            yield batch
            batch = []
            batch_tokens = 0
        batch.append(text)
        batch_tokens += est
    if batch:
        yield batch


def _should_send_output_dimension(model: str) -> bool:
    if model in MATRYOSHKA_MODELS:
        return True
    if model in _FIXED_MODEL_DIMENSIONS:
        return False
    return bool(env_setting("VOYAGE_OUTPUT_DIMENSION", "").strip())


def _parse_retry_after_seconds(headers) -> float | None:
    if headers is None:
        return None
    raw = headers.get("Retry-After") if hasattr(headers, "get") else None
    if not raw:
        return None
    text = str(raw).strip()
    if not text:
        return None
    try:
        seconds = float(text)
        if math.isfinite(seconds) and seconds >= 0:
            return min(seconds, MAX_RETRY_AFTER_SECONDS)
    except ValueError:
        pass
    try:
        dt = parsedate_to_datetime(text)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        delta = (dt - datetime.now(timezone.utc)).total_seconds()
        return max(0.0, min(delta, MAX_RETRY_AFTER_SECONDS))
    except (TypeError, ValueError, OverflowError):
        return None


def _is_batch_token_limit_error(detail: str) -> bool:
    lowered = detail.lower()
    return ("token" in lowered or "batch" in lowered) and (
        "limit" in lowered
        or "max" in lowered
        or "exceed" in lowered
        or "too many" in lowered
        or "too large" in lowered
    )


def _sanitize_error_detail(detail: str, api_key: str) -> str:
    cleaned = detail.strip()
    if api_key and api_key in cleaned:
        cleaned = cleaned.replace(api_key, "[REDACTED]")
    if len(cleaned) > 500:
        cleaned = cleaned[:497] + "..."
    return cleaned


def _vectors_from_voyage_payload(
    data: dict,
    *,
    expected_count: int,
    expected_dim: int,
) -> list[list[float]]:
    rows = data.get("data")
    if not isinstance(rows, list) or len(rows) != expected_count:
        raise VoyageEmbeddingError(
            f"Voyage /v1/embeddings returned {len(rows) if isinstance(rows, list) else 'invalid'} "
            f"rows; expected {expected_count}"
        )
    ordered = sorted(
        enumerate(rows),
        key=lambda pair: int(pair[1].get("index", pair[0]))
        if isinstance(pair[1], dict)
        else pair[0],
    )
    vectors: list[list[float]] = []
    for _pos, row in ordered:
        if not isinstance(row, dict):
            raise VoyageEmbeddingError("Voyage embedding row is not an object")
        embedding = row.get("embedding")
        if not isinstance(embedding, list) or not embedding:
            raise VoyageEmbeddingError("Voyage embedding row is missing a vector")
        values = [float(v) for v in embedding]
        if len(values) != expected_dim:
            raise VoyageEmbeddingError(
                f"Voyage embedding has {len(values)} dimensions; expected {expected_dim}"
            )
        vectors.append(values)
    return vectors


def _request_voyage_json(
    payload: dict[str, object],
    *,
    api_key: str,
    url: str,
    timeout_s: float | None,
    max_retries: int,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict:
    body = json.dumps(payload).encode("utf-8")
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "Accept": "application/json",
    }

    attempt = 0
    while True:
        check_cancelled()
        request = urllib.request.Request(
            url,
            data=body,
            method="POST",
            headers=headers,
        )
        try:
            open_kwargs = {} if timeout_s is None else {"timeout": timeout_s}
            with urllib.request.urlopen(request, **open_kwargs) as response:
                raw = response.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            detail = _sanitize_error_detail(
                exc.read().decode("utf-8", errors="replace"),
                api_key,
            )
            if exc.code in _RETRYABLE_STATUS_CODES and attempt < max_retries:
                retry_after = _parse_retry_after_seconds(exc.headers)
                delay = (
                    retry_after
                    if retry_after is not None
                    else min(
                        MAX_BACKOFF_SECONDS,
                        DEFAULT_INITIAL_BACKOFF_SECONDS * (2**attempt),
                    )
                )
                cancellable_sleep(delay, sleep_fn)
                attempt += 1
                continue
            raise VoyageEmbeddingError(
                f"Voyage HTTP {exc.code}: {detail or exc.reason}"
            ) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            if attempt < max_retries:
                delay = min(
                    MAX_BACKOFF_SECONDS,
                    DEFAULT_INITIAL_BACKOFF_SECONDS * (2**attempt),
                )
                cancellable_sleep(delay, sleep_fn)
                attempt += 1
                continue
            reason = _sanitize_error_detail(str(exc), api_key)
            raise VoyageEmbeddingError(
                f"Voyage API request failed after {attempt + 1} attempt(s): {reason}"
            ) from exc

        try:
            parsed = json.loads(raw) if raw else {}
        except json.JSONDecodeError as exc:
            raise VoyageEmbeddingError("Voyage API returned non-JSON output") from exc
        if not isinstance(parsed, dict):
            raise VoyageEmbeddingError("Voyage API returned a non-object JSON payload")
        return parsed


def embed_texts(
    texts: Sequence[str],
    *,
    input_type: str | None = "document",
    model: str | None = None,
    output_dimension: int | None = None,
    batch_size: int | None = None,
    max_tokens_per_batch: int | None = None,
    timeout_s: float | None = ...,  # type: ignore[assignment]
    max_retries: int | None = None,
    on_batch: Callable[[int, int], None] | None = None,
    on_chunk: Callable[[int, int], None] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> list[list[float]]:
    """Embed ``texts`` with Voyage AI and return one float vector per input string.

    Uses ``input_type="document"`` for corpus chunks and ``input_type="query"``
    for retrieval questions, respecting both per-batch item count and token
    count limits with automatic retry + exponential backoff on 429/5xx errors.
    """
    if input_type is not None and input_type not in _VALID_INPUT_TYPES:
        raise VoyageEmbeddingError(
            f"invalid Voyage input_type {input_type!r}; expected 'document', 'query', or None"
        )
    if not texts:
        return []

    api_key = voyage_api_key()
    if not api_key:
        raise VoyageEmbeddingError(
            "VOYAGE_API_KEY is not set in the environment or repo-root .env.local"
        )

    resolved_model = (model or voyage_model()).strip() or DEFAULT_VOYAGE_MODEL
    resolved_dim = (
        int(output_dimension)
        if output_dimension is not None
        else voyage_output_dimension(resolved_model)
    )
    if resolved_model in MATRYOSHKA_MODELS and resolved_dim not in MATRYOSHKA_DIMENSIONS:
        allowed = ", ".join(str(v) for v in sorted(MATRYOSHKA_DIMENSIONS))
        raise VoyageEmbeddingError(
            f"Voyage model {resolved_model!r} supports output_dimension in "
            f"{{{allowed}}}; got {resolved_dim}"
        )

    url = voyage_api_url()
    resolved_timeout = voyage_timeout_seconds() if timeout_s is ... else timeout_s
    resolved_retries = voyage_max_retries() if max_retries is None else max(0, int(max_retries))
    item_cap = voyage_batch_size() if batch_size is None else max(1, min(MAX_ITEMS_PER_BATCH, int(batch_size)))
    token_cap = (
        voyage_max_tokens_per_batch(resolved_model)
        if max_tokens_per_batch is None
        else max(1, int(max_tokens_per_batch))
    )
    send_dim = (
        output_dimension is not None or _should_send_output_dimension(resolved_model)
    )

    total = len(texts)
    vectors: list[list[float]] = []

    def _embed_single_batch(items: Sequence[str]) -> list[list[float]]:
        payload: dict[str, object] = {
            "model": resolved_model,
            "input": list(items),
            "truncation": True,
        }
        if input_type is not None:
            payload["input_type"] = input_type
        if send_dim:
            payload["output_dimension"] = resolved_dim
        try:
            response_data = _request_voyage_json(
                payload,
                api_key=api_key,
                url=url,
                timeout_s=resolved_timeout,
                max_retries=resolved_retries,
                sleep_fn=sleep_fn,
            )
            return _vectors_from_voyage_payload(
                response_data,
                expected_count=len(items),
                expected_dim=resolved_dim,
            )
        except VoyageEmbeddingError as exc:
            # Safety net: if Voyage still rejects a multi-item batch for token
            # count (e.g., dense Unicode/code BPE expansion), bisect and retry.
            if (
                len(items) > 1
                and "HTTP 400" in str(exc)
                and _is_batch_token_limit_error(str(exc))
            ):
                mid = len(items) // 2
                left = _embed_single_batch(items[:mid])
                right = _embed_single_batch(items[mid:])
                return left + right
            raise

    for batch in _iter_token_bounded_batches(
        texts, max_items=item_cap, max_tokens=token_cap
    ):
        base_done = len(vectors)
        batch_vectors = _embed_single_batch(batch)
        vectors.extend(batch_vectors)
        if on_chunk is not None:
            for offset in range(1, len(batch_vectors) + 1):
                on_chunk(base_done + offset, total)
        if on_batch is not None:
            on_batch(len(vectors), total)

    if len(vectors) != total:
        raise VoyageEmbeddingError(
            f"Voyage returned {len(vectors)} vectors for {total} inputs"
        )
    return vectors
