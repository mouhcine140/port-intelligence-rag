"""Hybrid retrieval: dense embeddings + TF-IDF, with optional neighbor expansion."""

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from src.chunker import Chunk
from src.config import MIN_SCORE, SEMANTIC_WEIGHT, TOP_K

MODES = ("semantic", "lexical", "hybrid")

# Very short chunks (a lone title, a page footer) often match a query well
# without containing an answer, so their score is reduced.
SHORT_CHUNK_TOKENS = 20
SHORT_CHUNK_FACTOR = 0.6

# Neighbor expansion: the best results can bring in up to MAX_NEIGHBORS chunks
# that sit right before or after them on the same page, so that the model sees
# a sentence cut at a chunk boundary in full.
EXPANDED_RESULTS = 3
MAX_NEIGHBORS = 3


def contextual_text(chunk: Chunk) -> str:
    """Text that is embedded: the chunk prefixed with its document name."""
    title = re.sub(r"[-_]+", " ", Path(chunk.source).stem)
    return f"Document : {title}. {chunk.text}"


class SearchIndex:
    """In-memory index: one embedding and one TF-IDF vector per chunk."""

    def __init__(self, model, chunks: list[Chunk], titles: dict[str, str] | None = None):
        if not chunks:
            raise ValueError("Cannot build an empty index")

        self.model = model
        self.chunks = list(chunks)
        self.titles = titles or {}
        self.vectors = np.asarray(
            model.encode([contextual_text(c) for c in self.chunks]),
            dtype=np.float32,
        )
        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            strip_accents="unicode",
            ngram_range=(1, 2),
            sublinear_tf=True,
        )
        try:
            self.tfidf = self.vectorizer.fit_transform([c.text for c in self.chunks])
        except ValueError as error:
            if "empty vocabulary" not in str(error):
                raise
            self.tfidf = None

    def semantic_scores(self, question: str) -> np.ndarray:
        return self.vectors @ self.model.encode_query(question)

    def lexical_scores(self, question: str) -> np.ndarray:
        if self.tfidf is None:
            return np.zeros(len(self.chunks))
        query = self.vectorizer.transform([question])
        return (self.tfidf @ query.T).toarray().ravel()


@dataclass
class HybridRetriever:
    """Ranks the chunks of an index for a question.

    mode="hybrid" scores each chunk with
    semantic_weight * cosine + (1 - semantic_weight) * tf-idf.
    The other modes and switches exist for the ablation study in evaluation/run.py.
    """

    index: SearchIndex
    mode: str = "hybrid"
    semantic_weight: float = SEMANTIC_WEIGHT
    min_score: float | None = MIN_SCORE
    expand_neighbors: bool = True
    penalize_short_chunks: bool = True

    def __post_init__(self):
        if self.mode not in MODES:
            raise ValueError(f"Unknown mode {self.mode!r}, expected one of {MODES}")
        if not 0 <= self.semantic_weight <= 1:
            raise ValueError("semantic_weight must be between 0 and 1")

    def scores(self, question: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (combined, semantic, lexical) scores for every chunk."""
        if not question.strip():
            raise ValueError("Empty question")

        semantic = self.index.semantic_scores(question)
        lexical = self.index.lexical_scores(question)

        if self.mode == "semantic":
            combined = semantic.copy()
        elif self.mode == "lexical":
            combined = lexical.copy()
        else:
            combined = (
                self.semantic_weight * semantic
                + (1 - self.semantic_weight) * lexical
            )

        if self.penalize_short_chunks:
            short = np.array(
                [c.token_count <= SHORT_CHUNK_TOKENS for c in self.index.chunks]
            )
            combined = np.where(short, combined * SHORT_CHUNK_FACTOR, combined)

        return combined, semantic, lexical

    def rank(self, question: str) -> list[int]:
        """Indices of all chunks, best first, without threshold or expansion."""
        combined, _, _ = self.scores(question)
        return [int(i) for i in np.argsort(-combined, kind="stable")]

    def _evidence(self, semantic, lexical, i) -> float:
        if self.mode == "semantic":
            return semantic[i]
        if self.mode == "lexical":
            return lexical[i]
        return max(semantic[i], lexical[i])

    def retrieve(self, question: str, top_k: int = TOP_K) -> list[dict]:
        """The context given to the LLM: top_k chunks above the threshold, then neighbors.

        An empty list means that nothing is relevant enough: the pipeline then
        abstains without calling the LLM.
        """
        if top_k <= 0:
            raise ValueError("top_k must be positive")

        combined, semantic, lexical = self.scores(question)
        ranked = np.argsort(-combined, kind="stable")

        chosen = [
            int(i) for i in ranked
            if self.min_score is None
            or self._evidence(semantic, lexical, i) >= self.min_score
        ][:top_k]

        if self.expand_neighbors:
            chosen += self._neighbors(chosen, combined)

        return [
            {
                "chunk": self.index.chunks[i],
                "score": float(combined[i]),
                "semantic_score": float(semantic[i]),
                "lexical_score": float(lexical[i]),
            }
            for i in chosen
        ]

    def _neighbors(self, chosen: list[int], combined: np.ndarray) -> list[int]:
        chunks = self.index.chunks
        candidates = set()

        for i in chosen[:EXPANDED_RESULTS]:
            for j in (i - 1, i + 1):
                if (
                    0 <= j < len(chunks)
                    and j not in chosen
                    and chunks[j].source == chunks[i].source
                    and chunks[j].page == chunks[i].page
                ):
                    candidates.add(j)

        return sorted(candidates, key=lambda j: (-combined[j], j))[:MAX_NEIGHBORS]
