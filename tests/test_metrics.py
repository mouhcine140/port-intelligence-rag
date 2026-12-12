import pytest

from evaluation.metrics import numbers_in, numbers_match, recall_at_k, reciprocal_rank

RANKED = [("a.pdf", 1), ("b.pdf", 2), ("a.pdf", 3)]


def test_recall_at_k():
    relevant = {("b.pdf", 2), ("a.pdf", 3)}
    assert recall_at_k(RANKED, relevant, 1) == 0
    assert recall_at_k(RANKED, relevant, 2) == 0.5
    assert recall_at_k(RANKED, relevant, 3) == 1
    with pytest.raises(ValueError):
        recall_at_k(RANKED, set(), 3)


def test_reciprocal_rank():
    assert reciprocal_rank(RANKED, {("b.pdf", 2)}) == 0.5
    assert reciprocal_rank(RANKED, {("c.txt", None)}) == 0
    assert reciprocal_rank(RANKED, {("a.pdf", 3)}, limit=2) == 0


def test_french_numbers_are_normalized():
    assert numbers_in("850 000 EVP, +9,3 % et 1 699 376") == ["850000", "9.3", "1699376"]


def test_numbers_match():
    assert numbers_match("120 points ; toutes les 4 heures.", "Il y a 120 points [1], relevés toutes les 4 heures.")
    assert numbers_match("3 673 MDhs", "3 637 MDhs") is False
    assert numbers_match("Le chef de quart.", "Le chef de quart [1].") is None
