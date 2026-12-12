import numpy as np
from sentence_transformers import SentenceTransformer
from src.config import EMBEDDING_MODEL


class EmbeddingModel:
    def __init__(self):
        self.model = SentenceTransformer(
            EMBEDDING_MODEL,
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

def contextual_text(chunk):
    from pathlib import Path
    import re

    title = Path(chunk.source).stem
    title = re.sub(r"[-_]+", " ", title)

    return f"Document : {title}. {chunk.text}"
