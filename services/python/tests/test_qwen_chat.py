"""Tests for the local Qwen chat rewrite and its host guards."""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from corpusfit.qwen_chat import (  # noqa: E402
    DEFAULT_CHAT_MODEL,
    ChatError,
    _assert_local_url,
    _clean_answer,
    chat_model,
    chat_url,
    rewrite_from_passages,
)
from corpusfit.qwen_embed import DEFAULT_MODEL, qwen_model  # noqa: E402


HITS = [
    {
        "chunk_id": 1,
        "body": "A piston compresses the mixture in the cylinder.",
        "similarity_1500": 0.91,
        "similarity_256": 0.88,
    }
]


class LocalChatGuardTests(unittest.TestCase):
    def test_rejects_non_local_chat_host(self) -> None:
        with self.assertRaises(ChatError):
            _assert_local_url("https://example.com/api/chat")

    def test_rejects_unexpected_port(self) -> None:
        with self.assertRaises(ChatError):
            _assert_local_url("http://127.0.0.1:8080/api/chat")

    def test_accepts_loopback_qwen_url(self) -> None:
        _assert_local_url("http://127.0.0.1:11434/api/chat")
        _assert_local_url("http://localhost:11434/api/chat")

    def test_chat_url_stays_on_local_ollama(self) -> None:
        self.assertEqual(chat_url(), "http://127.0.0.1:11434/api/chat")


class ChatModelDefaultTests(unittest.TestCase):
    def test_default_chat_model_is_qwen3_14b(self) -> None:
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("QWEN_CHAT_MODEL", None)
            self.assertEqual(chat_model(), "qwen3:14b")
            self.assertEqual(DEFAULT_CHAT_MODEL, "qwen3:14b")

    def test_chat_model_reads_qwen_chat_model(self) -> None:
        with patch.dict(os.environ, {"QWEN_CHAT_MODEL": "qwen3:30b"}):
            self.assertEqual(chat_model(), "qwen3:30b")

    def test_embeddings_do_not_use_the_chat_model(self) -> None:
        with patch.dict(
            os.environ,
            {"QWEN_CHAT_MODEL": "qwen3:14b", "QWEN_EMBED_MODEL": ""},
            clear=False,
        ):
            os.environ.pop("QWEN_EMBED_MODEL", None)
            self.assertEqual(qwen_model(), DEFAULT_MODEL)
            self.assertEqual(qwen_model(), "qwen3-embedding:latest")
            self.assertNotEqual(qwen_model(), chat_model())


class RewriteFallbackTests(unittest.TestCase):
    def test_empty_hits_skip_the_chat_model(self) -> None:
        with patch("corpusfit.qwen_chat.complete_chat") as complete:
            result = rewrite_from_passages("What is a piston?", [])
        complete.assert_not_called()
        self.assertFalse(result["rewrite_used"])
        self.assertIsNone(result["rewritten_answer"])

    def test_falls_back_when_ollama_is_unreachable(self) -> None:
        with patch("corpusfit.qwen_chat.qwen_reachable", return_value=False):
            result = rewrite_from_passages("What is a piston?", HITS)
        self.assertFalse(result["rewrite_used"])
        self.assertIsNone(result["rewritten_answer"])
        self.assertEqual(result["rewrite_fallback"], "local Ollama is not reachable")
        self.assertEqual(result["rewrite_model"], chat_model())

    def test_falls_back_when_chat_model_is_missing(self) -> None:
        with (
            patch("corpusfit.qwen_chat.qwen_reachable", return_value=True),
            patch(
                "corpusfit.qwen_chat._listed_model_names",
                return_value={"qwen3-embedding:latest"},
            ),
            patch("corpusfit.qwen_chat.complete_chat") as complete,
        ):
            result = rewrite_from_passages("What is a piston?", HITS)
        complete.assert_not_called()
        self.assertFalse(result["rewrite_used"])
        self.assertIn("is not available", result["rewrite_fallback"] or "")

    def test_falls_back_when_chat_request_fails(self) -> None:
        with (
            patch("corpusfit.qwen_chat.qwen_reachable", return_value=True),
            patch(
                "corpusfit.qwen_chat._listed_model_names",
                return_value={"qwen3:14b"},
            ),
            patch(
                "corpusfit.qwen_chat.complete_chat",
                side_effect=ChatError("Qwen HTTP 500 for chat"),
            ),
        ):
            result = rewrite_from_passages("What is a piston?", HITS)
        self.assertFalse(result["rewrite_used"])
        self.assertEqual(result["rewrite_fallback"], "Qwen HTTP 500 for chat")


class RewriteSuccessTests(unittest.TestCase):
    def test_rewrites_from_question_and_passages(self) -> None:
        captured: dict = {}

        def fake_complete(messages, *, model=None):
            captured["messages"] = messages
            captured["model"] = model
            return "<think>ignore this</think>\nA piston compresses the mixture."

        with (
            patch("corpusfit.qwen_chat.qwen_reachable", return_value=True),
            patch(
                "corpusfit.qwen_chat._listed_model_names",
                return_value={"qwen3:14b"},
            ),
            patch("corpusfit.qwen_chat.complete_chat", side_effect=fake_complete),
        ):
            result = rewrite_from_passages("What is a piston?", HITS)
        self.assertTrue(result["rewrite_used"])
        self.assertEqual(
            result["rewritten_answer"], "A piston compresses the mixture."
        )
        self.assertIsNone(result["rewrite_fallback"])
        self.assertEqual(captured["model"], chat_model())
        user_text = captured["messages"][1]["content"]
        self.assertIn("What is a piston?", user_text)
        self.assertIn("A piston compresses the mixture in the cylinder.", user_text)

    def test_strips_thinking_blocks(self) -> None:
        self.assertEqual(
            _clean_answer("<think>plan</think>\nFinal answer."),
            "Final answer.",
        )


if __name__ == "__main__":
    unittest.main()
