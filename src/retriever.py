import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from src.config import TOP_K, SEMANTIC_WEIGHT
from src.embeddings import EmbeddingModel, contextual_text
from src.vector_store import VectorStore


class Retriever:

    def __init__(
        self,
        embedding_model: EmbeddingModel,
        vector_store: VectorStore,
        semantic_weight: float = SEMANTIC_WEIGHT,
    ):
        if not 0 <= semantic_weight <= 1:
            raise ValueError("Invalid semantic weight")

        self.embedding_model = embedding_model
        self.vector_store = vector_store
        self.semantic_weight = semantic_weight

        self.lexical = TfidfVectorizer(
            lowercase=True,
            strip_accents="unicode",
            ngram_range=(1, 2),
            sublinear_tf=True,
        )

        self.lexical_matrix = None

        if self.vector_store.chunks:
            texts = [
                contextual_text(chunk)
                for chunk in self.vector_store.chunks
            ]

            try:
                self.lexical_matrix = (
                    self.lexical.fit_transform(texts)
                )
            except ValueError as error:
                if "empty vocabulary" not in str(error):
                    raise

    def retrieve(
        self,
        question: str,
        top_k: int = TOP_K,
        min_score: float | None = None,
    ):
        if top_k <= 0:
            raise ValueError("top_k must be positive")

        if not question.strip():
            raise ValueError("Empty question")

        if not self.vector_store.chunks:
            return []

        query = self.embedding_model.encode_query(question)

        semantic_scores = self.vector_store.vectors @ query

        if self.lexical_matrix is not None:
            lexical_scores = (
                self.lexical_matrix
                @ self.lexical.transform([question]).T
            ).toarray().ravel()

            scores = (
                self.semantic_weight * semantic_scores
                + (1 - self.semantic_weight) * lexical_scores
            )
        else:
            lexical_scores = np.zeros(len(semantic_scores))
            scores = semantic_scores

        indices = np.argsort(scores)[::-1]

        results = []

        for index in indices:
            semantic = float(semantic_scores[index])
            lexical = float(lexical_scores[index])

            if min_score is not None:
                if max(semantic, lexical) < min_score:
                    continue

            results.append({
                "chunk": self.vector_store.chunks[index],
                "score": float(scores[index]),
                "semantic_score": semantic,
                "lexical_score": lexical,
            })

            if len(results) >= top_k:
                break

        return results
