from pathlib import Path

import pymupdf
import pytest

from src.chunker import Chunk
from src.config import DOCUMENTS_DIR
from src.document_loader import load_document, table_to_sentences
from src.pipeline import NO_ANSWER, SYSTEM_PROMPT, RAGPipeline, build_index, create_pipeline
from src.retrieval import SearchIndex
from tests.conftest import FakeProvider


class FakeRetriever:

    def __init__(self, results, titles=None):
        self.results = results
        self.index = type("Index", (), {"titles": titles or {}})()

    def retrieve(self, question, top_k=6):
        return self.results


def results():
    chunk = Chunk("1", "rag.pdf", 2, "RAG signifie Retrieval-Augmented Generation.", 10)
    return [{"chunk": chunk, "score": 0.8}]


def test_no_relevant_context_skips_the_llm():
    provider = FakeProvider()
    result = RAGPipeline(FakeRetriever([]), provider).ask("Question hors corpus")

    assert result["abstained"] is True
    assert result["answer"] == NO_ANSWER
    assert provider.calls == []


def test_answer_with_valid_citation():
    result = RAGPipeline(FakeRetriever(results()), FakeProvider("RAG [1]")).ask("Q ?")

    assert result["abstained"] is False
    assert [s["source"] for s in result["sources"]] == ["rag.pdf"]


@pytest.mark.parametrize("answer", ["Sans citation.", "Citation inventée [99]"])
def test_unknown_or_missing_citation_gives_no_source(answer):
    result = RAGPipeline(FakeRetriever(results()), FakeProvider(answer)).ask("Q ?")

    assert result["sources"] == []
    assert len(result["retrieved_sources"]) == 1


def test_model_abstention_is_detected():
    result = RAGPipeline(FakeRetriever(results()), FakeProvider(NO_ANSWER)).ask("Q ?")

    assert result["abstained"] is True
    assert result["sources"] == []


def test_prompt_has_document_page_and_title():
    provider = FakeProvider()
    pipeline = RAGPipeline(FakeRetriever(results(), {"rag.pdf": "Rapport test"}), provider)
    pipeline.ask("Question test")
    prompt, system = provider.calls[0]

    assert "[1] Document : rag.pdf, page 2" in prompt
    assert "Titre : Rapport test" in prompt
    assert "Question : Question test" in prompt
    assert system == SYSTEM_PROMPT


def test_table_to_sentences_keeps_headers_next_to_values():
    rows = [["Indicateur", "2026", "2025"], ["Chiffre d'affaires", "100 MDhs", "80 MDhs"]]

    assert table_to_sentences(rows) == [
        "Indicateur: Chiffre d'affaires ; 2026: 100 MDhs ; 2025: 80 MDhs."
    ]
    assert table_to_sentences([["Seulement un en-tête"]]) == []


def test_pdf_tables_are_extracted(tmp_path):
    path = tmp_path / "table.pdf"
    document = pymupdf.open()
    page = document.new_page()
    cells = [["Engin", "Nombre"], ["Portiques", "6"], ["Grues", "12"]]
    for r, row in enumerate(cells):
        for c, text in enumerate(row):
            rect = pymupdf.Rect(72 + 150 * c, 72 + 30 * r, 222 + 150 * c, 102 + 30 * r)
            page.draw_rect(rect)
            page.insert_text((rect.x0 + 5, rect.y0 + 20), text)
    document.save(path)

    texts = [p.text for p in load_document(path)]

    assert "Engin: Portiques ; Nombre: 6." in texts
    assert "Engin: Grues ; Nombre: 12." in texts
    assert len(load_document(path, with_tables=False)) == 1


def test_end_to_end_on_demo_corpus(fake_model):
    """Index the real demo documents, then answer with a fake LLM."""
    paths = sorted(Path(DOCUMENTS_DIR).glob("0*"))
    assert len(paths) == 3

    index = build_index(paths, fake_model)
    assert isinstance(index, SearchIndex)
    assert {c.source for c in index.chunks} == {p.name for p in paths}
    assert "PORT ATLAS" in index.titles["01_operations_terminal.pdf"]

    provider = FakeProvider("Le terminal a 6 portiques de quai [1].")
    result = create_pipeline(index, provider).ask(
        "Combien de portiques de quai possède le terminal Alpha ?"
    )

    assert result["abstained"] is False
    assert result["sources"][0]["source"] == "01_operations_terminal.pdf"
