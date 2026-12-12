import pytest

from src.chunker import Chunk
from src.retrieval import HybridRetriever, SearchIndex, contextual_text


def chunk(i, text, source="a.pdf", page=1, tokens=30):
    return Chunk(str(i), source, page, text, tokens)


@pytest.fixture
def index(fake_model):
    chunks = [
        chunk(0, "Le terminal dispose de six portiques de quai."),
        chunk(1, "La maintenance des portiques a lieu tous les trente jours."),
        chunk(2, "Les conteneurs frigorifiques sont branchés au parc.", page=2),
        chunk(3, "Une phrase sans rapport avec le reste.", source="b.txt", page=None),
    ]
    return SearchIndex(fake_model, chunks, {"a.pdf": "Titre A"})


def test_contextual_text_prefixes_document_name():
    assert contextual_text(chunk(0, "Texte", source="plan_de-maintenance.pdf")) == (
        "Document : plan de maintenance. Texte"
    )


def test_empty_index_is_rejected(fake_model):
    with pytest.raises(ValueError):
        SearchIndex(fake_model, [])


@pytest.mark.parametrize("mode", ["semantic", "lexical", "hybrid"])
def test_each_mode_ranks_the_matching_chunk_first(index, mode):
    retriever = HybridRetriever(index, mode=mode)
    assert retriever.rank("maintenance des portiques")[0] == 1


def test_rank_covers_all_chunks(index):
    assert sorted(HybridRetriever(index).rank("portiques")) == [0, 1, 2, 3]


def test_invalid_settings(index):
    with pytest.raises(ValueError):
        HybridRetriever(index, mode="bm42")
    with pytest.raises(ValueError):
        HybridRetriever(index, semantic_weight=1.5)
    with pytest.raises(ValueError):
        HybridRetriever(index).retrieve("   ")
    with pytest.raises(ValueError):
        HybridRetriever(index).retrieve("portiques", top_k=0)


def test_threshold_returns_nothing_for_unrelated_question(index):
    assert HybridRetriever(index).retrieve("football coupe du monde") == []


def test_neighbor_expansion_stays_on_the_same_page(index):
    retriever = HybridRetriever(index, expand_neighbors=True)
    results = retriever.retrieve("six portiques de quai terminal", top_k=1)
    assert [r["chunk"].id for r in results] == ["0", "1"]

    no_expansion = HybridRetriever(index, expand_neighbors=False)
    assert len(no_expansion.retrieve("six portiques de quai terminal", top_k=1)) == 1


def test_short_chunks_are_penalized(fake_model):
    chunks = [chunk(0, "portiques", tokens=1), chunk(1, "portiques de quai", tokens=30)]
    index = SearchIndex(fake_model, chunks)

    plain, _, _ = HybridRetriever(index, penalize_short_chunks=False).scores("portiques")
    penalized, _, _ = HybridRetriever(index, penalize_short_chunks=True).scores("portiques")

    assert penalized[0] == pytest.approx(0.6 * plain[0])
    assert penalized[1] == pytest.approx(plain[1])
