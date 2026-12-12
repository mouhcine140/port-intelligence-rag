"""Test doubles, so that the suite runs without downloading any model."""

import re
import zlib

import numpy as np
import pytest


class FakeTokenizer:
    """One token per word or punctuation mark, like a (very) simple tokenizer."""

    def __init__(self):
        self.vocab: dict[str, int] = {}
        self.words: list[str] = []

    def encode(self, text, add_special_tokens=False, verbose=False):
        ids = []
        for word in re.findall(r"\w+|[^\w\s]", text):
            if word not in self.vocab:
                self.vocab[word] = len(self.words)
                self.words.append(word)
            ids.append(self.vocab[word])
        return ids

    def decode(self, ids, skip_special_tokens=True):
        text = " ".join(self.words[i] for i in ids)
        return re.sub(r" ([.,;:!?])", r"\1", text)


class FakeEmbeddingModel:
    """Deterministic bag-of-words embeddings: texts that share words are close."""

    dimensions = 256

    def __init__(self):
        self.tokenizer = FakeTokenizer()

    def _vector(self, text):
        vector = np.zeros(self.dimensions)
        for word in re.findall(r"\w+", text.lower()):
            vector[zlib.crc32(word.encode()) % self.dimensions] += 1
        norm = np.linalg.norm(vector)
        return vector / norm if norm else vector

    def encode(self, texts):
        return np.array([self._vector(t) for t in texts])

    def encode_query(self, question):
        return self._vector(question)


@pytest.fixture
def tokenizer():
    return FakeTokenizer()


@pytest.fixture
def fake_model():
    return FakeEmbeddingModel()


class FakeProvider:

    def __init__(self, answer="Réponse [1]"):
        self.answer = answer
        self.calls = []

    def generate(self, prompt, system=""):
        self.calls.append((prompt, system))
        return self.answer


@pytest.fixture
def provider():
    return FakeProvider()
