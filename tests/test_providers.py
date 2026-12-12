from unittest.mock import Mock, patch
import pytest
from src.providers.ollama import OllamaProvider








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