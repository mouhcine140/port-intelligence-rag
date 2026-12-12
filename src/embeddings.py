import numpy as np

from src.config import EMBEDDING_MODEL


class EmbeddingModel:
    """Sentence-transformers wrapper. The model must already be downloaded."""

    def __init__(self, model_name: str = EMBEDDING_MODEL):
        # Imported here so that tests and tools that never load the model
        # do not need torch.
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(
            model_name,
            device="cpu",
            local_files_only=True,
        )

    @property
    def tokenizer(self):
        return self.model.tokenizer

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            raise ValueError("No text to encode")

        return self.model.encode(
            texts,
            batch_size=16,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

    def encode_query(self, question: str) -> np.ndarray:
        if not question.strip():
            raise ValueError("Empty question")

        return self.encode([question])[0]
