import json
from dataclasses import asdict
from pathlib import Path
import numpy as np
from src.chunker import Chunk


class VectorStore:
    def __init__(self):
        self.chunks: list[Chunk] = []
        self.vectors = None

    def build(self, chunks: list[Chunk], vectors: np.ndarray):
        vectors = np.asarray(vectors, dtype=np.float32)

        if vectors.ndim != 2 or len(chunks) != len(vectors):
            raise ValueError("Chunks and vectors do not match")

        if not chunks:
            raise ValueError("Cannot build an empty index")

        self.chunks = list(chunks)
        self.vectors = vectors

    def search(self, query: np.ndarray, top_k: int = 4):
        if self.vectors is None:
            return []

        if top_k <= 0:
            raise ValueError("top_k must be positive")

        query = np.asarray(query, dtype=np.float32)

        if query.shape != (self.vectors.shape[1],):
            raise ValueError("Invalid query dimensions")

        scores = self.vectors @ query
        indices = np.argsort(scores)[::-1][:top_k]

        return [
            {
                "chunk": self.chunks[i],
                "score": float(scores[i]),
            }
            for i in indices
        ]

    def save(self, directory: Path):
        if self.vectors is None:
            raise ValueError("Index is empty")

        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)

        np.save(directory / "vectors.npy", self.vectors)

        metadata = [asdict(chunk) for chunk in self.chunks]

        with open(directory / "chunks.json", "w", encoding="utf-8") as file:
            json.dump(metadata, file, ensure_ascii=False, indent=2)

    def load(self, directory: Path):
        directory = Path(directory)

        vectors = np.load(
            directory / "vectors.npy",
            allow_pickle=False,
        )

        with open(directory / "chunks.json", encoding="utf-8") as file:
            metadata = json.load(file)

        chunks = [Chunk(**item) for item in metadata]

        self.build(chunks, vectors)