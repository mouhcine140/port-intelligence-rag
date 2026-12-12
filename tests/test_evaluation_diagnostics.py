import pytest

from evaluation.metrics import citation_coverage, numbers_in, numbers_match
from evaluation.run import verify_benchmark


def test_citation_number_is_not_a_quantity():
    assert numbers_match("4 portiques", "6 portiques [4]") is False
    assert numbers_in("24 portiques [1, 2]") == ["24"]


def test_negative_sign_preserved():
    assert numbers_match("+9,3 %", "−9,3 %") is False
    assert numbers_match("-9,3 %", "−9,3 %") is True


def test_explicit_units():
    assert numbers_match("24 portiques", "24 tonnes") is False
    assert numbers_match("1 193 MDhs", "1 193 MDH [1]") is True


def test_citation_coverage_multiple_pages():
    question = {"expected_sources": [{"source": "a.pdf", "page": 1},
                                     {"source": "b.pdf", "page": 2}]}
    assert citation_coverage(question, [{"source": "a.pdf", "page": 1}]) == 0.5
    assert citation_coverage(question, question["expected_sources"]) == 1
    assert citation_coverage({"expected_sources": []}, []) is None


def test_full_benchmark_rejects_incomplete_corpus():
    with pytest.raises(ValueError, match="SHA-256"):
        verify_benchmark("regression", {}, 40, [])
    verify_benchmark("demo", {}, 34, [])
