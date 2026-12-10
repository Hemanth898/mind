"""Unit tests for MindCare AI core logic."""

from __future__ import annotations

import importlib
import json
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch


def _load_app():
    """Import app.py with minimal stubs if streamlit/requests are absent."""
    if "streamlit" not in sys.modules:
        st_stub = types.ModuleType("streamlit")
        st_stub.session_state = types.SimpleNamespace()
        sys.modules["streamlit"] = st_stub

    if "requests" not in sys.modules:
        req_stub = types.ModuleType("requests")

        class _RequestException(Exception):
            pass

        class _ConnectionError(_RequestException):
            pass

        class _Timeout(_RequestException):
            pass

        req_stub.exceptions = types.SimpleNamespace(
            RequestException=_RequestException,
            ConnectionError=_ConnectionError,
            Timeout=_Timeout,
        )
        req_stub.get = MagicMock()
        req_stub.post = MagicMock()
        sys.modules["requests"] = req_stub

    root = str(Path(__file__).resolve().parent.parent)
    if root not in sys.path:
        sys.path.insert(0, root)

    if "app" in sys.modules:
        return importlib.reload(sys.modules["app"])
    return importlib.import_module("app")


app = _load_app()


class TestMindCareAI(unittest.TestCase):
    def test_model_filtering_and_selection(self) -> None:
        models = ["nomic-embed-text:latest", "llama3.1:8b", "qwen2.5:3b"]
        chat_models = [m for m in models if app.is_chat_model(m)]
        self.assertEqual(chat_models, ["llama3.1:8b", "qwen2.5:3b"])
        self.assertEqual(app.pick_default_model(chat_models), "qwen2.5:3b")
        self.assertIsNone(app.pick_default_model([]))

    def test_build_ollama_messages_includes_mood_and_skips_errors(self) -> None:
        chat = {
            "mood": "Anxious",
            "custom_mood": "worried about tomorrow's exam",
            "messages": [
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Offline error", "is_error": True},
                {"role": "assistant", "content": "Hello! How can I help?"},
                {"role": "user", "content": "What is 2 + 2?"},
            ],
        }
        msgs = app.build_ollama_messages(chat)
        self.assertEqual(msgs[0]["role"], "system")
        self.assertIn("Anxious", msgs[0]["content"])
        self.assertIn("worried about tomorrow's exam", msgs[0]["content"])
        self.assertEqual(
            [(m["role"], m["content"]) for m in msgs[1:]],
            [
                ("user", "Hi"),
                ("assistant", "Hello! How can I help?"),
                ("user", "What is 2 + 2?"),
            ],
        )

    def test_safety_risk_detection_and_safe_confirmation(self) -> None:
        self.assertEqual(app.assess_safety_risk("This exam is killing me"), (False, None))
        is_crisis, cat = app.assess_safety_risk("I want to kill myself")
        self.assertTrue(is_crisis)
        self.assertEqual(cat, "suicidal_or_self_harm")

        history = [
            {"role": "user", "content": "I feel like ending it"},
            {"role": "assistant", "content": "Crisis support...", "is_crisis": True},
            {"role": "user", "content": "No, I'm safe now"},
        ]
        self.assertEqual(app.assess_safety_risk("No, I'm safe now", history), (False, None))

        history_unsafe = [
            {"role": "user", "content": "I feel like ending it"},
            {"role": "assistant", "content": "Crisis support...", "is_crisis": True},
            {"role": "user", "content": "I am alone and not safe"},
        ]
        self.assertEqual(
            app.assess_safety_risk("I am alone and not safe", history_unsafe),
            (True, "suicidal_or_self_harm"),
        )

    def test_stream_ollama_reply_parses_ndjson(self) -> None:
        lines = [
            json.dumps({"message": {"content": "Hello "}, "done": False}),
            json.dumps({"message": {"content": "world!"}, "done": True}),
        ]
        mock_resp = MagicMock()
        mock_resp.__enter__.return_value = mock_resp
        mock_resp.__exit__.return_value = False
        mock_resp.iter_lines.return_value = lines

        with patch.object(app.requests, "post", return_value=mock_resp):
            chunks = list(app.stream_ollama_reply([{"role": "user", "content": "hi"}], "qwen2.5:3b"))

        self.assertEqual("".join(chunks), "Hello world!")


if __name__ == "__main__":
    unittest.main()
