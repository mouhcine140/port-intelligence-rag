from unittest.mock import Mock, patch
import pytest
from src.providers.claude import ClaudeProvider
from src.providers.ollama import OllamaProvider


def test_claude_missing_api_key():
    with patch("src.providers.claude.ANTHROPIC_API_KEY", ""):
        with pytest.raises(ValueError):
            ClaudeProvider()


def test_claude_missing_model():
    with patch("src.providers.claude.ANTHROPIC_API_KEY", "test-key"):
        with patch("src.providers.claude.ANTHROPIC_MODEL", ""):
            with pytest.raises(ValueError):
                ClaudeProvider()


def test_claude_generation():
    with patch("src.providers.claude.ANTHROPIC_API_KEY", "test-key"):
        with patch("src.providers.claude.ANTHROPIC_MODEL", "test-model"):
            with patch("src.providers.claude.Anthropic") as client:

                response = Mock()
                response.content = [
                    Mock(type="text", text="Test answer")
                ]

                client.return_value.messages.create.return_value = response

                provider = ClaudeProvider()
                answer = provider.generate(
                    "Test question",
                    system="Test instructions",
                )

                assert answer == "Test answer"

                client.return_value.messages.create.assert_called_once()

                arguments = (
                    client.return_value.messages.create.call_args.kwargs
                )

                assert arguments["model"] == "test-model"
                assert arguments["system"] == "Test instructions"


def test_ollama_generation():
    with patch("src.providers.ollama.requests.post") as post:

        response = Mock()
        response.json.return_value = {
            "message": {
                "content": "Test answer"
            }
        }

        post.return_value = response

        provider = OllamaProvider()
        answer = provider.generate(
            "Test question",
            system="Test instructions",
        )

        assert answer == "Test answer"

        payload = post.call_args.kwargs["json"]

        assert payload["messages"][0]["role"] == "system"
        assert payload["messages"][1]["role"] == "user"

        response.raise_for_status.assert_called_once()