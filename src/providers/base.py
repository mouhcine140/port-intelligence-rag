from abc import ABC, abstractmethod


class LLMProvider(ABC):

    @abstractmethod
    def generate(self, prompt: str, system: str = "") -> str:
        """Return the model's answer to the prompt."""
