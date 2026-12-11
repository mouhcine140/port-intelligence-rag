import numpy as np
import pytest

from src.chunker import Chunk
from src.vector_store import VectorStore


@pytest.fixture
def store():
    chunks = [
        Chunk("1", "rag.txt", None, "RAG architecture", 2),
        Chunk("2", "port.txt", None, "Port logistics", 2),
        Chunk("3", "sport.txt", None, "Football", 1),
    ]

    vectors = np.array([
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ])

    vector_store = VectorStore()
    vector_store.build(chunks, vectors)

    return vector_store


def test_search_ranking(store):
    query = np.array([1.0, 0.0, 0.0])

    results = store.search(query, top_k=1)

    assert results[0]["chunk"].id == "1"
    assert results[0]["score"] == pytest.approx(1.0)


def test_top_k(store):
    query = np.array([1.0, 0.0, 0.0])

    assert len(store.search(query, top_k=2)) == 2


def test_empty_store():
    store = VectorStore()

    assert store.search(np.array([1.0, 0.0])) == []


def test_invalid_dimensions(store):
    with pytest.raises(ValueError):
        store.search(np.array([1.0, 0.0]))


def test_persistence(store, tmp_path):
    store.save(tmp_path)

    loaded = VectorStore()
    loaded.load(tmp_path)

    assert loaded.chunks == store.chunks
    np.testing.assert_allclose(
        loaded.vectors,
        store.vectors,
    )