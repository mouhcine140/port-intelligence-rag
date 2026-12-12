from unittest.mock import Mock, patch

import pytest
import requests

from src.providers.ollama import OllamaProvider, OllamaUnavailableError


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


def test_clear_error_when_ollama_is_not_running():
    with patch("src.providers.ollama.requests.post", side_effect=requests.ConnectionError):
        with pytest.raises(OllamaUnavailableError, match="ollama serve"):
            OllamaProvider().generate("Question")


def test_clear_error_when_model_is_missing():
    with patch("src.providers.ollama.requests.post") as post:
        post.return_value = Mock(status_code=404)
        with pytest.raises(OllamaUnavailableError, match="ollama pull"):
            OllamaProvider().generate("Question")
