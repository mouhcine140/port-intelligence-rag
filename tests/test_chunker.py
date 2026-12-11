import pytest
from transformers import AutoTokenizer

from src.chunker import TextChunker
from src.config import EMBEDDING_MODEL
from src.document_loader import DocumentPage


@pytest.fixture(scope="module")
def tokenizer():
    return AutoTokenizer.from_pretrained(
        EMBEDDING_MODEL,
        local_files_only=True,
    )


def test_chunk_size(tokenizer):
    page = DocumentPage(
        source="sample.txt",
        page=None,
        text="Le port traite des conteneurs. " * 100,
    )

    chunks = TextChunker(tokenizer).split(page)

    assert len(chunks) > 1
    assert all(chunk.token_count <= 100 for chunk in chunks)


def test_metadata_preservation(tokenizer):
    page = DocumentPage("sample.pdf", 3, "Port logistics.")

    chunks = TextChunker(tokenizer).split(page)

    assert chunks[0].source == "sample.pdf"
    assert chunks[0].page == 3


def test_empty_document(tokenizer):
    page = DocumentPage("empty.txt", None, "")

    assert TextChunker(tokenizer).split(page) == []


def test_invalid_overlap(tokenizer):
    with pytest.raises(ValueError):
        TextChunker(tokenizer, chunk_size=100, overlap=100)


def test_stable_chunk_id(tokenizer):
    page = DocumentPage("sample.txt", None, "Port logistics.")

    chunker = TextChunker(tokenizer)

    assert chunker.split(page)[0].id == chunker.split(page)[0].id


def test_overlap(tokenizer):
    text = "Le port traite des marchandises. " * 100
    page = DocumentPage("sample.txt", None, text)

    chunker = TextChunker(tokenizer, chunk_size=100, overlap=20)
    chunks = chunker.split(page)

    tokens = tokenizer.encode(
        text,
        add_special_tokens=False,
        truncation=False,
    )

    expected = tokenizer.decode(
        tokens[80:180],
        skip_special_tokens=True,
    ).strip()

    assert chunks[1].text == expected
