from anthropic import Anthropic

from src.providers.base import LLMProvider
from src.config import (
    ANTHROPIC_API_KEY,
    ANTHROPIC_MODEL,
    MAX_OUTPUT_TOKENS,
)


class ClaudeProvider(LLMProvider):

    def __init__(self):
        if not ANTHROPIC_API_KEY:
            raise ValueError("Missing Anthropic API key")

        if not ANTHROPIC_MODEL:
            raise ValueError("Missing Anthropic model")

        self.client = Anthropic(
            api_key=ANTHROPIC_API_KEY,
            timeout=60.0,
        )

    def generate(self, prompt: str, system: str = "") -> str:
        response = self.client.messages.create(
            model=ANTHROPIC_MODEL,
            max_tokens=MAX_OUTPUT_TOKENS,
            system=system,
            messages=[
                {
                    "role": "user",
                    "content": prompt,
                }
            ],
        )

        answer = "\n".join(
            block.text
            for block in response.content
            if block.type == "text"
        )

        if not answer.strip():
            raise RuntimeError("Empty response from Claude")

        return answer.strip()