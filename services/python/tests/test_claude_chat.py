"""Unit tests for Claude answer generation with mocked Messages API calls."""

from __future__ import annotations

import email.message
import io
import json
import os
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from corpusfit.app import app, health  # noqa: E402
from corpusfit.claude_chat import (  # noqa: E402
    CLAUDE_API_URL,
    CLAUDE_API_VERSION,
    CLAUDE_MODELS,
    DEFAULT_CLAUDE_MODEL,
    ClaudeModelError,
    claude_api_key,
    claude_configured,
    claude_info,
    claude_model,
    rewrite_with_claude,
)
from corpusfit.pipeline import ask_collection  # noqa: E402
from corpusfit.qwen_chat import _rewrite_messages  # noqa: E402
from corpusfit.retrieve import RetrieveResult, RetrievedChunk  # noqa: E402

SECRET = "sk-ant-test-secret-0123456789"
QUESTION = "What is a barometer?"
HITS = [{"chunk_id": 1, "body": "A barometer measures atmospheric pressure."}]


def _response(payload: dict) -> MagicMock:
    resp = MagicMock()
    resp.read.return_value = json.dumps(payload).encode("utf-8")
    resp.__enter__.return_value = resp
    resp.__exit__.return_value = False
    return resp


def _message(text: str, model: str = DEFAULT_CLAUDE_MODEL) -> dict:
    return {
        "type": "message",
        "model": model,
        "stop_reason": "end_turn",
        "content": [
            {"type": "thinking", "thinking": "", "signature": "sig"},
            {"type": "text", "text": text},
        ],
    }


def _http_error(code: int, body: dict | str) -> urllib.error.HTTPError:
    raw = body if isinstance(body, str) else json.dumps(body)
    headers = email.message.Message()
    headers["retry-after"] = "0"
    return urllib.error.HTTPError(
        CLAUDE_API_URL, code, f"HTTP {code}", headers, io.BytesIO(raw.encode("utf-8"))
    )


class ClaudeChatTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        clean_env = {k: v for k, v in os.environ.items() if not k.startswith("CLAUDE_")}
        for patcher in (
            patch.dict(os.environ, clean_env, clear=True),
            patch("corpusfit.envfile._REPO_ROOT", self.root),
            patch("corpusfit.claude_chat._sleep"),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.opener = MagicMock()
        opener_patch = patch(
            "corpusfit.claude_chat.urllib.request.build_opener", return_value=self.opener
        )
        opener_patch.start()
        self.addCleanup(opener_patch.stop)

    def _sent(self) -> tuple[str, dict[str, str], dict]:
        request = self.opener.open.call_args.args[0]
        headers = {k.lower(): v for k, v in request.header_items()}
        return request.full_url, headers, json.loads(request.data.decode("utf-8"))

    def _ask(self, **kwargs) -> dict:
        result = RetrieveResult(
            corpus_id=1,
            question=QUESTION,
            question_chunks=(),
            corpus_chunk_count=10,
            candidate_count=2,
            keep_count=1,
            hits=(
                RetrievedChunk(
                    chunk_id=1,
                    document_id=1,
                    body=HITS[0]["body"],
                    metadata=None,
                    similarity_256=0.8,
                    similarity_1500=0.9,
                ),
            ),
        )
        with (
            patch("corpusfit.embed.voyage_configured", return_value=False),
            patch("corpusfit.pipeline.qwen_reachable", return_value=False),
            patch("corpusfit.pipeline.retrieve", return_value=result),
        ):
            return ask_collection(QUESTION, corpus_source="britannica", **kwargs)

    def test_key_loads_from_env_local_and_process_env_wins(self) -> None:
        self.assertFalse(claude_configured())
        (self.root / ".env.local").write_text(f"CLAUDE_API_KEY={SECRET}\n", encoding="utf-8")
        self.assertEqual(claude_api_key(), SECRET)
        os.environ["CLAUDE_API_KEY"] = "from-process"
        self.assertEqual(claude_api_key(), "from-process")

    def test_default_and_configured_model(self) -> None:
        self.assertEqual(claude_model(), "claude-sonnet-5-6")
        (self.root / ".env.local").write_text("CLAUDE_MODEL=claude-opus-5-6\n", encoding="utf-8")
        self.assertEqual(claude_model(), "claude-opus-5-6")

    def test_unknown_configured_model_is_rejected_without_echoing_it(self) -> None:
        os.environ["CLAUDE_API_KEY"] = SECRET
        os.environ["CLAUDE_MODEL"] = SECRET
        with self.assertRaises(ClaudeModelError) as ctx:
            claude_model()
        self.assertNotIn(SECRET, str(ctx.exception))
        info = claude_info()
        self.assertIsNone(info["model"])
        self.assertIn("CLAUDE_MODEL", str(info["error"]))
        self.assertNotIn(SECRET, json.dumps(info))

    def test_request_reuses_existing_prompt(self) -> None:
        os.environ["CLAUDE_API_KEY"] = SECRET
        self.opener.open.return_value = _response(_message("It measures pressure."))
        result = rewrite_with_claude(QUESTION, HITS)
        self.assertEqual(
            result,
            {
                "rewritten_answer": "It measures pressure.",
                "rewrite_used": True,
                "rewrite_model": "claude-sonnet-5-6",
                "rewrite_fallback": None,
            },
        )
        url, headers, body = self._sent()
        self.assertEqual(url, CLAUDE_API_URL)
        self.assertEqual(headers["authorization"], f"Bearer {SECRET}")
        self.assertEqual(headers["anthropic-version"], CLAUDE_API_VERSION)
        self.assertNotIn("anthropic-workspace-id", headers)
        system, user = _rewrite_messages(QUESTION, HITS)
        self.assertEqual(body["model"], "claude-sonnet-5-6")
        self.assertEqual(body["system"], system["content"])
        self.assertEqual(body["messages"], [user])
        self.assertEqual(set(body), {"model", "max_tokens", "system", "messages"})

    def test_override_and_workspace(self) -> None:
        os.environ["CLAUDE_API_KEY"] = SECRET
        os.environ["CLAUDE_WORKSPACE_ID"] = "wrkspc_test"
        self.opener.open.return_value = _response(_message("Answer.", "claude-opus-5-6"))
        result = rewrite_with_claude(QUESTION, HITS, model="claude-opus-5-6")
        _, headers, body = self._sent()
        self.assertEqual(body["model"], "claude-opus-5-6")
        self.assertEqual(headers["anthropic-workspace-id"], "wrkspc_test")
        self.assertEqual(result["rewrite_model"], "claude-opus-5-6")

    def test_unknown_override_never_calls_api(self) -> None:
        os.environ["CLAUDE_API_KEY"] = SECRET
        with self.assertRaises(ClaudeModelError):
            rewrite_with_claude(QUESTION, HITS, model="claude-unknown")
        self.opener.open.assert_not_called()

    def test_empty_hits_skip_api(self) -> None:
        os.environ["CLAUDE_API_KEY"] = SECRET
        result = rewrite_with_claude(QUESTION, [])
        self.assertFalse(result["rewrite_used"])
        self.assertIsNone(result["rewrite_fallback"])
        self.opener.open.assert_not_called()

    def test_http_error_falls_back_and_redacts_key(self) -> None:
        os.environ["CLAUDE_API_KEY"] = SECRET
        self.opener.open.side_effect = _http_error(
            401, {"type": "error", "error": {"type": "authentication_error", "message": SECRET}}
        )
        result = rewrite_with_claude(QUESTION, HITS)
        self.assertFalse(result["rewrite_used"])
        self.assertIn("Claude HTTP 401", result["rewrite_fallback"])
        self.assertNotIn(SECRET, json.dumps(result))

    def test_network_error_redacts_key(self) -> None:
        os.environ["CLAUDE_API_KEY"] = SECRET
        self.opener.open.side_effect = urllib.error.URLError(f"boom {SECRET}")
        result = rewrite_with_claude(QUESTION, HITS)
        self.assertFalse(result["rewrite_used"])
        self.assertNotIn(SECRET, json.dumps(result))

    def test_retries_overloaded_response(self) -> None:
        os.environ["CLAUDE_API_KEY"] = SECRET
        self.opener.open.side_effect = [_http_error(529, "overloaded"), _response(_message("Ok."))]
        result = rewrite_with_claude(QUESTION, HITS)
        self.assertTrue(result["rewrite_used"])
        self.assertEqual(self.opener.open.call_count, 2)

    def test_refusal_and_empty_answer_fall_back(self) -> None:
        os.environ["CLAUDE_API_KEY"] = SECRET
        refused = {**_message("No."), "stop_reason": "refusal"}
        empty = {**_message(""), "stop_reason": "max_tokens"}
        for payload in (refused, empty):
            self.opener.open.return_value = _response(payload)
            result = rewrite_with_claude(QUESTION, HITS)
            self.assertFalse(result["rewrite_used"])
            self.assertTrue(result["rewrite_fallback"])

    def test_ask_uses_claude_when_key_is_set(self) -> None:
        os.environ["CLAUDE_API_KEY"] = SECRET
        self.opener.open.return_value = _response(_message("Pressure.", "claude-haiku-5-5"))
        events: list[dict] = []
        with patch("corpusfit.pipeline.rewrite_from_passages") as qwen:
            payload = self._ask(claude_model="claude-haiku-5-5", on_progress=events.append)
        qwen.assert_not_called()
        self.assertEqual(payload["rewrite_provider"], "claude")
        self.assertEqual(payload["rewrite_model"], "claude-haiku-5-5")
        self.assertEqual(payload["hits"][0]["body"], HITS[0]["body"])
        self.assertNotIn(SECRET, json.dumps(payload))
        self.assertNotIn(SECRET, json.dumps(events))

    def test_ask_uses_qwen_without_key(self) -> None:
        qwen_result = {
            "rewritten_answer": "Qwen.",
            "rewrite_used": True,
            "rewrite_model": "qwen3:14b",
            "rewrite_fallback": None,
        }
        with patch("corpusfit.pipeline.rewrite_from_passages", return_value=qwen_result) as qwen:
            payload = self._ask()
        qwen.assert_called_once()
        self.opener.open.assert_not_called()
        self.assertEqual(payload["rewrite_provider"], "qwen")
        self.assertEqual(payload["rewrite_model"], "qwen3:14b")

    def test_fastapi_validates_and_forwards_model(self) -> None:
        client = TestClient(app)
        with patch("corpusfit.app.ask_collection", return_value={"hits": []}) as ask_mock:
            bad = client.post("/ask", json={"question": QUESTION, "claude_model": "gpt-x"})
            self.assertEqual(bad.status_code, 400)
            ask_mock.assert_not_called()
            good = client.post(
                "/ask",
                json={
                    "question": QUESTION,
                    "corpus_source": "britannica",
                    "claude_model": "claude-fable-5-2",
                },
            )
            self.assertEqual(good.status_code, 200)
            self.assertEqual(ask_mock.call_args.kwargs["claude_model"], "claude-fable-5-2")

    def test_invalid_configured_model_returns_400(self) -> None:
        os.environ["CLAUDE_API_KEY"] = SECRET
        os.environ["CLAUDE_MODEL"] = "nope"
        with patch("corpusfit.pipeline.retrieve") as retrieve_mock:
            response = TestClient(app).post(
                "/ask", json={"question": QUESTION, "corpus_source": "britannica"}
            )
        self.assertEqual(response.status_code, 400)
        retrieve_mock.assert_not_called()

    def test_health_reports_claude_status(self) -> None:
        with (
            patch("corpusfit.app._database_status", return_value={"reachable": True, "detail": "ok"}),
            patch("corpusfit.app.qwen_reachable", return_value=False),
        ):
            off = health()
            os.environ["CLAUDE_API_KEY"] = SECRET
            os.environ["CLAUDE_MODEL"] = "claude-opus-5-6"
            on = health()
        self.assertFalse(off["claude"]["configured"])
        self.assertEqual(off["chat_provider"], "qwen")
        self.assertTrue(on["claude"]["configured"])
        self.assertEqual(on["chat_provider"], "claude")
        self.assertEqual(on["chat_model"], "claude-opus-5-6")
        self.assertEqual([m["id"] for m in on["claude"]["models"]], list(CLAUDE_MODELS))
        self.assertNotIn(SECRET, json.dumps(on))


if __name__ == "__main__":
    unittest.main()
