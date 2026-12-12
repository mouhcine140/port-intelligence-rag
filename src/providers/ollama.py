import requests

from src.config import (
    MAX_OUTPUT_TOKENS,
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
    OLLAMA_NUM_CTX,
    OLLAMA_TIMEOUT,
    TEMPERATURE,
)
from src.providers.base import LLMProvider


class OllamaUnavailableError(RuntimeError):
    """Ollama cannot be reached, or the model is missing."""


class OllamaProvider(LLMProvider):

    def __init__(self, base_url: str = OLLAMA_BASE_URL, model: str = OLLAMA_MODEL):
        self.base_url = base_url.rstrip("/")
        self.model = model

    def generate(self, prompt: str, system: str = "") -> str:
        messages = []

        if system:
            messages.append({"role": "system", "content": system})

        messages.append({"role": "user", "content": prompt})

        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": TEMPERATURE,
                "num_ctx": OLLAMA_NUM_CTX,
                "num_predict": MAX_OUTPUT_TOKENS,
            },
        }

        try:
            response = requests.post(
                f"{self.base_url}/api/chat",
                json=payload,
                timeout=OLLAMA_TIMEOUT,
            )
        except requests.ConnectionError as error:
            raise OllamaUnavailableError(
                f"Ollama ne répond pas sur {self.base_url}. "
                "Lance l'application Ollama ou `ollama serve`."
            ) from error

        if response.status_code == 404:
            raise OllamaUnavailableError(
                f"Le modèle {self.model} est absent. "
                f"Télécharge-le avec `ollama pull {self.model}`."
            )

        response.raise_for_status()

        return response.json()["message"]["content"].strip()
