from src.chunker import Chunk
from src.rag_pipeline import RAGPipeline, NO_ANSWER


class FakeRetriever:

    def __init__(self, results):
        self.results = results

    def retrieve(self, question, top_k=4, min_score=None):
        return self.results


class FakeProvider:

    def __init__(self, answer):
        self.answer = answer
        self.called = False

    def generate(self, prompt, system=""):
        self.called = True
        return self.answer


def sample_results():
    chunk = Chunk(
        id="1",
        source="rag.txt",
        page=None,
        text="RAG signifie Retrieval-Augmented Generation.",
        token_count=10,
    )

    return [{"chunk": chunk, "score": 0.8}]


def test_no_relevant_context():
    provider = FakeProvider("Unused answer")

    rag = RAGPipeline(
        FakeRetriever([]),
        provider,
    )

    result = rag.ask("Question hors corpus")

    assert result["abstained"] is True
    assert result["answer"] == NO_ANSWER
    assert result["sources"] == []
    assert provider.called is False


def test_answer_with_citation():
    provider = FakeProvider(
        "RAG signifie Retrieval-Augmented Generation. [1]"
    )

    rag = RAGPipeline(
        FakeRetriever(sample_results()),
        provider,
    )

    result = rag.ask("Que signifie RAG ?")

    assert result["abstained"] is False
    assert len(result["sources"]) == 1
    assert result["sources"][0]["source"] == "rag.txt"


def test_answer_without_citation():
    provider = FakeProvider(
        "RAG signifie Retrieval-Augmented Generation."
    )

    rag = RAGPipeline(
        FakeRetriever(sample_results()),
        provider,
    )

    result = rag.ask("Que signifie RAG ?")

    assert result["sources"] == []
    assert len(result["retrieved_sources"]) == 1


def test_invalid_citation():
    provider = FakeProvider("Une reponse avec citation [99]")

    rag = RAGPipeline(
        FakeRetriever(sample_results()),
        provider,
    )

    result = rag.ask("Question")

    assert result["sources"] == []


def test_model_abstention():
    provider = FakeProvider(NO_ANSWER)

    rag = RAGPipeline(
        FakeRetriever(sample_results()),
        provider,
    )

    result = rag.ask("Question")

    assert result["abstained"] is True
    assert result["sources"] == []