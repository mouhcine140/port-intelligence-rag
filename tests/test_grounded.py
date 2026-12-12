from types import SimpleNamespace
import numpy as np
from src.grounded import table_rows, GroundedRetriever, GroundedPipeline, GroundedProvider


def test_financial_template_preserves_periods():
    text = ("2026 2025 VARIATION " + "3ème Trimestre Cumul à fin Septembre " * 3
            + "100 MDhs 300 MDhs 80 MDhs 250 MDhs +25% +20% Chiffre d’affaires")
    rows = table_rows(text)
    assert len(rows) == 2
    assert "trimestre 2026 : 100 MDhs" in rows[0]
    assert "trimestre 2025 : 80 MDhs" in rows[0]
    assert "variation : +25%" in rows[0]
    assert "septembre 2026 : 300 MDhs" in rows[1]
    assert "septembre 2025 : 250 MDhs" in rows[1]


def test_no_table_no_reconstruction():
    assert table_rows("Une phrase avec 2026 et 100 MDhs") == []


def test_neighbor_expansion_same_page_only():
    class Model:
        def encode(self, texts):
            return np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
        def encode_query(self, question):
            return np.array([1.0, 0.0])
    chunks = [SimpleNamespace(source="a.pdf", page=1, text="maintenance portique", token_count=30),
              SimpleNamespace(source="a.pdf", page=1, text="detail technique", token_count=30),
              SimpleNamespace(source="a.pdf", page=2, text="autre page", token_count=30)]
    results = GroundedRetriever(Model(), chunks).retrieve("maintenance", top_k=1)
    assert [r["chunk"] for r in results] == chunks[:2]


def test_prompt_has_document_and_page():
    rag = GroundedPipeline(None, None, {"doc.pdf": "Rapport test"})
    prompt = rag.build_prompt("Question test", [{"chunk": SimpleNamespace(source="doc.pdf", page=2, text="Preuve") }])
    assert "[1] Document : doc.pdf, page 2" in prompt
    assert "Titre : Rapport test" in prompt
    assert "Passage : Preuve" in prompt


def test_grounded_provider_uses_system_prompt():
    class Fake:
        def generate(self, prompt, system=""):
            assert "Ne confonds pas les documents fictifs" in system
            return "Réponse"
    assert GroundedProvider(Fake()).generate("test") == "Réponse"
