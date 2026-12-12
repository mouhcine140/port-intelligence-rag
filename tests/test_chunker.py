import pytest

from src.chunker import TextChunker
from src.config import EMBEDDING_MODEL
from src.document_loader import DocumentPage

# The `tokenizer` fixture (tests/conftest.py) is a fake word tokenizer, so these
# tests need no download. test_real_tokenizer checks the real one when available.


def test_chunk_size(tokenizer):
    text = "Le RAG utilise des documents. " * 100

    page = DocumentPage("test.txt", None, text)
    chunker = TextChunker(tokenizer)

    chunks = chunker.split(page)

    assert len(chunks) > 1
    assert all(0 < c.token_count <= 100 for c in chunks)


def test_metadata_preservation(tokenizer):
    page = DocumentPage(
        "sample.pdf",
        3,
        "Le RAG combine recherche et generation.",
    )

    chunks = TextChunker(tokenizer).split(page)

    assert chunks[0].source == "sample.pdf"
    assert chunks[0].page == 3


def test_empty_document(tokenizer):
    page = DocumentPage("empty.txt", None, "")

    assert TextChunker(tokenizer).split(page) == []


def test_invalid_overlap(tokenizer):
    with pytest.raises(ValueError):
        TextChunker(
            tokenizer,
            chunk_size=100,
            overlap=100,
        )


def test_stable_chunk_id(tokenizer):
    page = DocumentPage(
        "test.txt",
        None,
        "Un document de reference.",
    )

    chunker = TextChunker(tokenizer)

    first = chunker.split(page)
    second = chunker.split(page)

    assert first == second


def test_sentence_boundaries(tokenizer):
    text = "Le RAG utilise des documents. " * 30

    page = DocumentPage("test.txt", None, text)

    chunks = TextChunker(
        tokenizer,
        chunk_size=40,
        overlap=10,
    ).split(page)

    assert len(chunks) > 1

    for chunk in chunks:
        assert chunk.text.startswith("Le RAG")
        assert chunk.text.endswith(".")


def test_long_sentence(tokenizer):
    text = "document " * 200

    page = DocumentPage("test.txt", None, text)

    chunks = TextChunker(tokenizer).split(page)

    assert len(chunks) > 1
    assert all(0 < c.token_count <= 100 for c in chunks)


def test_overlap(tokenizer):
    sentence = "Le RAG utilise des documents."

    page = DocumentPage(
        "test.txt",
        None,
        " ".join([sentence] * 10),
    )

    chunker = TextChunker(
        tokenizer,
        chunk_size=40,
        overlap=15,
    )

    chunks = chunker.split(page)

    assert len(chunks) > 1

    for first, second in zip(chunks, chunks[1:], strict=False):
        first_sentences = first.text.split(". ")
        last_sentence = first_sentences[-1]

        assert second.text.startswith(last_sentence)


@pytest.mark.model
def test_real_tokenizer():
    transformers = pytest.importorskip("transformers")
    try:
        real = transformers.AutoTokenizer.from_pretrained(
            EMBEDDING_MODEL, local_files_only=True
        )
    except OSError:
        pytest.skip("MiniLM tokenizer not downloaded")

    page = DocumentPage("test.txt", None, "Le RAG utilise des documents. " * 100)
    chunks = TextChunker(real).split(page)

    assert len(chunks) > 1
    assert all(0 < c.token_count <= 100 for c in chunks)
