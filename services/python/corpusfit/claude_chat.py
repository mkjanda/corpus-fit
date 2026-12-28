"""Write an answer from retrieved passages with Anthropic's Claude Messages API.

Configuration is read from the process environment, then repo-root
``.env.local``, then ``.env`` via ``corpusfit.envfile.env_setting``.
``CLAUDE_API_KEY`` is only sent to ``https://api.anthropic.com/v1/messages``
and is never logged or returned.

The prompt is the same one the local Qwen rewrite uses.
"""

from __future__ import annotations

import http.client
import json
import math
import time
import urllib.error
import urllib.request
from typing import Sequence

from corpusfit.envfile import env_setting
from corpusfit.qwen_chat import _clean_answer, _fallback, _rewrite_messages

CLAUDE_API_URL = "https://api.anthropic.com/v1/messages"
CLAUDE_API_VERSION = "2026-10-21"
DEFAULT_CLAUDE_MODEL = "claude-sonnet-5-6"
# Current Claude API model IDs from
# https://platform.claude.com/docs/en/about-claude/models/overview
CLAUDE_MODELS: dict[str, str] = {
    "claude-sonnet-5-6": "Claude Sonnet 5.6",
    "claude-opus-5-6": "Claude Opus 5.6",
    "claude-haiku-5-5": "Claude Haiku 5.5",
    "claude-fable-5-2": "Claude Fable 5.2",
}
# Adaptive thinking counts toward max_tokens, so leave room for both.
CLAUDE_MAX_TOKENS = 16000
DEFAULT_TIMEOUT_SECONDS = 300.0
_MAX_RETRIES = 2
_MAX_RETRY_DELAY_SECONDS = 10.0
_RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504, 529})


class ClaudeChatError(RuntimeError):
    """Raised when a Claude answer cannot be produced."""


class ClaudeModelError(ValueError):
    """Raised when a requested or configured Claude model is not allowed."""


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: ANN001
        raise ClaudeChatError("refusing redirect from the Claude API")


def claude_api_key() -> str:
    """Return ``CLAUDE_API_KEY`` without ever logging or exposing it."""
    return env_setting("CLAUDE_API_KEY", "").strip()


def claude_configured() -> bool:
    """Return True when ``CLAUDE_API_KEY`` is set in env or repo-root env files."""
    return bool(claude_api_key())


def _allowed_models_text() -> str:
    return ", ".join(CLAUDE_MODELS)


def validate_claude_model(model: object) -> str:
    """Return ``model`` when it is a known Claude model ID, else raise."""
    if isinstance(model, str) and model.strip() in CLAUDE_MODELS:
        return model.strip()
    raise ClaudeModelError(
        f"Unsupported Claude model. Choose one of: {_allowed_models_text()}."
    )


def claude_model() -> str:
    """Return the configured ``CLAUDE_MODEL`` (default ``claude-sonnet-5-6``)."""
    configured = env_setting("CLAUDE_MODEL", DEFAULT_CLAUDE_MODEL).strip()
    if not configured:
        return DEFAULT_CLAUDE_MODEL
    if configured not in CLAUDE_MODELS:
        raise ClaudeModelError(
            f"CLAUDE_MODEL is not a supported Claude model. "
            f"Use one of: {_allowed_models_text()}."
        )
    return configured


def resolve_claude_model(requested: str | None = None) -> str:
    """Prefer a per-request model override, else the configured default."""
    if requested is not None and requested != "":
        return validate_claude_model(requested)
    return claude_model()


def claude_timeout_seconds() -> float | None:
    """Return the Claude request timeout in seconds (`None` = unlimited)."""
    raw = env_setting("CLAUDE_TIMEOUT_SECONDS", str(int(DEFAULT_TIMEOUT_SECONDS))).strip()
    if raw.lower() in {"0", "none", "off", "unlimited"}:
        return None
    try:
        value = float(raw)
    except ValueError:
        return DEFAULT_TIMEOUT_SECONDS
    if not math.isfinite(value) or value < 0:
        return DEFAULT_TIMEOUT_SECONDS
    return None if value == 0 else value


def claude_info() -> dict[str, object]:
    """Return safe Claude configuration metadata. Never includes the API key."""
    error: str | None = None
    model: str | None
    try:
        model = claude_model()
    except ClaudeModelError as exc:
        model = None
        error = str(exc)
    return {
        "configured": claude_configured(),
        "model": model,
        "default_model": DEFAULT_CLAUDE_MODEL,
        "models": [{"id": key, "label": label} for key, label in CLAUDE_MODELS.items()],
        "error": error,
    }


def rewrite_with_claude(
    question: str,
    hits: Sequence[dict],
    *,
    model: str | None = None,
) -> dict:
    """Answer ``question`` from retrieved ``hits`` with Claude.

    Returns the same fields as ``qwen_chat.rewrite_from_passages``.
    """
    resolved = resolve_claude_model(model)
    if not hits:
        return {
            "rewritten_answer": None,
            "rewrite_used": False,
            "rewrite_model": resolved,
            "rewrite_fallback": None,
        }
    try:
        text, answered_by = complete_claude(_rewrite_messages(question, hits), model=resolved)
    except ClaudeChatError as exc:
        return _fallback(resolved, str(exc))
    cleaned = _clean_answer(text)
    if not cleaned:
        return _fallback(answered_by, "Claude returned an empty answer")
    return {
        "rewritten_answer": cleaned,
        "rewrite_used": True,
        "rewrite_model": answered_by,
        "rewrite_fallback": None,
    }


def complete_claude(messages: Sequence[dict], *, model: str) -> tuple[str, str]:
    """Send one Messages API request and return ``(text, model)``."""
    resolved = validate_claude_model(model)
    api_key = claude_api_key()
    if not api_key:
        raise ClaudeChatError(
            "CLAUDE_API_KEY is not set in the environment or repo-root .env.local"
        )
    system = "\n\n".join(m["content"] for m in messages if m.get("role") == "system")
    turns = [
        {"role": m["role"], "content": m["content"]}
        for m in messages
        if m.get("role") != "system"
    ]
    payload: dict[str, object] = {
        "model": resolved,
        "max_tokens": CLAUDE_MAX_TOKENS,
        "messages": turns,
    }
    if system:
        payload["system"] = system

    data = _request_claude(payload, api_key=api_key)
    stop_reason = data.get("stop_reason")
    if stop_reason == "refusal":
        raise ClaudeChatError("Claude declined to answer")
    blocks = data.get("content")
    if not isinstance(blocks, list):
        raise ClaudeChatError("Claude /v1/messages returned no content")
    text = "".join(
        block["text"]
        for block in blocks
        if isinstance(block, dict)
        and block.get("type") == "text"
        and isinstance(block.get("text"), str)
    )
    if not text.strip() and stop_reason == "max_tokens":
        raise ClaudeChatError("Claude reached its output limit before answering")
    reported = data.get("model")
    answered_by = reported if isinstance(reported, str) and reported in CLAUDE_MODELS else resolved
    return text, answered_by


def _sanitize(detail: str, api_key: str) -> str:
    cleaned = detail.strip()
    if api_key:
        cleaned = cleaned.replace(api_key, "[REDACTED]")
        escaped = repr(api_key)[1:-1]
        cleaned = cleaned.replace(escaped, "[REDACTED]")
    if len(cleaned) > 500:
        cleaned = cleaned[:497] + "..."
    return cleaned


def _error_detail(exc: urllib.error.HTTPError, api_key: str) -> str:
    try:
        raw = exc.read().decode("utf-8", errors="replace")
    except (OSError, http.client.HTTPException, AttributeError):
        raw = ""
    detail = raw
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        parsed = None
    if isinstance(parsed, dict) and isinstance(parsed.get("error"), dict):
        error = parsed["error"]
        kind = str(error.get("type") or "").strip()
        message = str(error.get("message") or "").strip()
        detail = ": ".join(part for part in (kind, message) if part) or raw
    return _sanitize(detail or str(exc.reason or ""), api_key)


def _retry_delay(exc: urllib.error.HTTPError, attempt: int) -> float:
    raw = exc.headers.get("retry-after") if exc.headers is not None else None
    try:
        delay = float(raw) if raw else float(2**attempt)
    except ValueError:
        delay = float(2**attempt)
    if not math.isfinite(delay) or delay < 0:
        delay = float(2**attempt)
    return min(delay, _MAX_RETRY_DELAY_SECONDS)


def _sleep(seconds: float) -> None:
    time.sleep(seconds)


def _request_claude(payload: dict[str, object], *, api_key: str) -> dict:
    if not api_key.isascii() or not api_key.isprintable() or any(c.isspace() for c in api_key):
        raise ClaudeChatError("CLAUDE_API_KEY contains invalid characters")
    headers = {
        "Authorization": f"Bearer {api_key}",
        "anthropic-version": CLAUDE_API_VERSION,
        "Content-Type": "application/json",
        "Accept": "application/json",
    }
    workspace = env_setting("CLAUDE_WORKSPACE_ID", "").strip()
    if workspace:
        headers["anthropic-workspace-id"] = workspace
    body = json.dumps(payload).encode("utf-8")
    timeout_s = claude_timeout_seconds()
    open_kwargs = {} if timeout_s is None else {"timeout": timeout_s}
    opener = urllib.request.build_opener(_NoRedirect)

    attempt = 0
    while True:
        request = urllib.request.Request(
            CLAUDE_API_URL, data=body, method="POST", headers=headers
        )
        try:
            with opener.open(request, **open_kwargs) as response:
                raw = response.read()
            break
        except ClaudeChatError:
            raise
        except urllib.error.HTTPError as exc:
            if exc.code in _RETRYABLE_STATUS_CODES and attempt < _MAX_RETRIES:
                _sleep(_retry_delay(exc, attempt))
                attempt += 1
                continue
            detail = _error_detail(exc, api_key)
            raise ClaudeChatError(f"Claude HTTP {exc.code}: {detail}") from None
        except TimeoutError:
            raise ClaudeChatError("Claude request timed out") from None
        except (urllib.error.URLError, OSError, http.client.HTTPException, ValueError) as exc:
            reason = _sanitize(str(exc), api_key)
            raise ClaudeChatError(f"Claude API request failed: {reason}") from None

    try:
        parsed = json.loads(raw.decode("utf-8")) if raw else {}
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise ClaudeChatError("Claude API returned non-JSON output") from None
    if not isinstance(parsed, dict):
        raise ClaudeChatError("Claude API returned a non-object JSON payload")
    return parsed
