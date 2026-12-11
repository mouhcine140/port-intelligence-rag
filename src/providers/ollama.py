import requests
from src.providers.base import LLMProvider
from src.config import (
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
    OLLAMA_NUM_CTX,
    MAX_OUTPUT_TOKENS,
    TEMPERATURE,
)


class OllamaProvider(LLMProvider):

    def generate(self, prompt: str, system: str = "") -> str:
        messages = []

        if system:
            messages.append({
                "role": "system",
                "content": system,
            })

        messages.append({
            "role": "user",
            "content": prompt,
        })

        payload = {
            "model": OLLAMA_MODEL,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": TEMPERATURE,
                "num_ctx": OLLAMA_NUM_CTX,
                "num_predict": MAX_OUTPUT_TOKENS,
            },
        }

        response = requests.post(
            f"{OLLAMA_BASE_URL}/api/chat",
            json=payload,
            timeout=180,
        )

        response.raise_for_status()

        return response.json()["message"]["content"].strip()