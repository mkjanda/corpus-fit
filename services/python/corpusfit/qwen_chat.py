"""Rewrite a retrieved answer with the local Qwen chat model.

Chat stays on this machine: the same host and port rules as ``qwen_embed``.
Embeddings continue to use ``QWEN_EMBED_MODEL``. This module never sends
text to the chat model for embedding, and never sends embedding requests
to the chat model.
"""

from __future__ import annotations

import json
import math
import re
import urllib.error
import urllib.request
from typing import Sequence
from urllib.parse import urlparse

from corpusfit.envfile import env_setting
from corpusfit.qwen_embed import QWEN_BASE_URL, qwen_reachable

QWEN_CHAT_PATH = "/api/chat"
DEFAULT_CHAT_MODEL = "qwen3:14b"
_ALLOWED_HOSTS = {"127.0.0.1", "localhost"}
DEFAULT_TIMEOUT_SECONDS = 600.0
_TIMEOUT_SECONDS = DEFAULT_TIMEOUT_SECONDS
_PROBE_TIMEOUT_SECONDS = 15.0
_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


class ChatError(RuntimeError):
    """Raised when a local Qwen chat rewrite cannot be produced."""


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: ANN001
        raise ChatError(f"refusing redirect from local Qwen to {newurl}")


def chat_model() -> str:
    return env_setting("QWEN_CHAT_MODEL", DEFAULT_CHAT_MODEL)


def chat_timeout_seconds() -> float | None:
    """Return timeout for local Qwen chat rewrites (`None` = unlimited)."""
    raw = env_setting(
        "QWEN_CHAT_TIMEOUT_SECONDS",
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


def chat_url() -> str:
    url = QWEN_BASE_URL.rstrip("/") + QWEN_CHAT_PATH
    _assert_local_url(url)
    return url


def rewrite_from_passages(question: str, hits: Sequence[dict]) -> dict:
    """Rewrite ``question`` from retrieved ``hits``, or explain the fallback.

    Returns ``rewritten_answer``, ``rewrite_used``, ``rewrite_model``, and
    ``rewrite_fallback``. Empty hit lists skip the chat model. If Ollama or
    the chat model is unavailable, ``rewrite_used`` is false and
    ``rewrite_fallback`` names the reason.
    """
    model = chat_model()
    if not hits:
        return {
            "rewritten_answer": None,
            "rewrite_used": False,
            "rewrite_model": model,
            "rewrite_fallback": None,
        }
    if not qwen_reachable():
        return _fallback(model, "local Ollama is not reachable")
    try:
        names = _listed_model_names()
        if not _model_is_listed(model, names):
            return _fallback(model, f"chat model {model} is not available")
        text = complete_chat(_rewrite_messages(question, hits), model=model)
    except ChatError as exc:
        return _fallback(model, str(exc))
    cleaned = _clean_answer(text)
    if not cleaned:
        return _fallback(model, "chat model returned an empty rewrite")
    return {
        "rewritten_answer": cleaned,
        "rewrite_used": True,
        "rewrite_model": model,
        "rewrite_fallback": None,
    }


def chat_model_available(model: str | None = None) -> bool:
    """Return True when local Ollama lists the chat model."""
    wanted = model or chat_model()
    try:
        names = _listed_model_names()
    except ChatError:
        return False
    return _model_is_listed(wanted, names)


def complete_chat(messages: Sequence[dict], *, model: str | None = None) -> str:
    """Send a non-streaming chat request to local Ollama and return the text."""
    payload = {
        "model": model or chat_model(),
        "messages": list(messages),
        "stream": False,
        "think": False,
    }
    data = _request_json("POST", chat_url(), payload)
    message = data.get("message")
    if isinstance(message, dict):
        content = message.get("content")
        if isinstance(content, str):
            return content
    response = data.get("response")
    if isinstance(response, str):
        return response
    raise ChatError("Qwen /api/chat returned no assistant text")


def _fallback(model: str, reason: str) -> dict:
    return {
        "rewritten_answer": None,
        "rewrite_used": False,
        "rewrite_model": model,
        "rewrite_fallback": reason,
    }


def _rewrite_messages(question: str, hits: Sequence[dict]) -> list[dict]:
    blocks = []
    for index, hit in enumerate(hits, start=1):
        body = str(hit.get("body") or "").strip()
        blocks.append(f"Passage {index}:\n{body}")
    passages = "\n\n".join(blocks)
    return [
        {
            "role": "system",
            "content": (
                "You answer questions using only the retrieved passages. "
                "Write a concise answer to the question. If the passages do "
                "not contain the answer, say that the retrieved passages do "
                "not contain enough information. Do not invent facts that "
                "are not in the passages."
            ),
        },
        {
            "role": "user",
            "content": f"Question:\n{question}\n\nRetrieved passages:\n{passages}",
        },
    ]


def _clean_answer(text: str) -> str:
    stripped = _THINK_BLOCK.sub("", text or "")
    return stripped.strip()


def _listed_model_names() -> set[str]:
    data = _request_json(
        "GET",
        QWEN_BASE_URL.rstrip("/") + "/api/tags",
        None,
        timeout_s=_PROBE_TIMEOUT_SECONDS,
    )
    rows = data.get("models")
    if not isinstance(rows, list):
        raise ChatError("Qwen /api/tags returned no model list")
    names: set[str] = set()
    for row in rows:
        if not isinstance(row, dict):
            continue
        for key in ("name", "model"):
            value = row.get(key)
            if isinstance(value, str) and value.strip():
                names.add(value.strip())
    return names


def _model_is_listed(wanted: str, names: set[str]) -> bool:
    if wanted in names:
        return True
    prefix = wanted + "-"
    return any(name.startswith(prefix) for name in names)


def _request_json(
    method: str,
    url: str,
    payload: dict | None,
    *,
    timeout_s: float | None = ...,  # type: ignore[assignment]
) -> dict:
    _assert_local_url(url)
    resolved_timeout = chat_timeout_seconds() if timeout_s is ... else timeout_s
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
    except ChatError:
        raise
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise ChatError(f"Qwen HTTP {exc.code} for {url}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise ChatError(f"Qwen is not reachable at {QWEN_BASE_URL}: {exc}") from exc
    except TimeoutError as exc:
        raise ChatError(f"Qwen chat request timed out for {url}: {exc}") from exc
    try:
        parsed = json.loads(raw) if raw else {}
    except json.JSONDecodeError as exc:
        raise ChatError("Qwen returned non-JSON output") from exc
    if not isinstance(parsed, dict):
        raise ChatError("Qwen returned a non-object JSON payload")
    return parsed


def _assert_local_url(url: str) -> None:
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    if parsed.scheme not in {"http", "https"} or host not in _ALLOWED_HOSTS:
        raise ChatError(f"refusing to send chat data to non-local host: {url}")
    port = parsed.port if parsed.port is not None else (443 if parsed.scheme == "https" else 80)
    if port != 11434:
        raise ChatError(f"refusing Qwen URL with unexpected port: {url}")
