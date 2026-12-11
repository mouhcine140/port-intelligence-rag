from src.config import TOP_K
from src.embeddings import EmbeddingModel
from src.vector_store import VectorStore


class Retriever:
    def __init__(
        self,
        embedding_model: EmbeddingModel,
        vector_store: VectorStore,
    ):
        self.embedding_model = embedding_model
        self.vector_store = vector_store

    def retrieve(
        self,
        question: str,
        top_k: int = TOP_K,
        min_score: float | None = None,
    ):
        query = self.embedding_model.encode_query(question)
        results = self.vector_store.search(query, top_k)

        if min_score is not None:
            results = [
                result for result in results
                if result["score"] >= min_score
            ]

        return results