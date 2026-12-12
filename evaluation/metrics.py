"""Evaluation metrics. Pure functions, unit-tested in tests/test_metrics.py."""

import re
from statistics import mean

Source = tuple[str, int | None]


def expected_set(question: dict) -> set[Source]:
    return {(s["source"], s["page"]) for s in question["expected_sources"]}


def chunk_key(chunk) -> Source:
    return (chunk.source, chunk.page)


def recall_at_k(ranked: list[Source], relevant: set[Source], k: int) -> float:
    """Share of the expected (document, page) pairs found in the first k results."""
    if not relevant:
        raise ValueError("No relevant source")
    return len(relevant & set(ranked[:k])) / len(relevant)


def reciprocal_rank(ranked: list[Source], relevant: set[Source], limit: int = 10) -> float:
    """1 / rank of the first relevant result, 0 if none in the first `limit` results."""
    for rank, key in enumerate(ranked[:limit], start=1):
        if key in relevant:
            return 1 / rank
    return 0.0


# These lexical diagnostics are not a semantic correctness score.
CITATION = re.compile(r"\[\s*\d+(?:\s*[,;]\s*\d+)*\s*\]")
NUMBER = re.compile(r"(?<!\d)[+\-−]?\s*(?:\d{1,3}(?: \d{3})+(?:[.,]\d+)?|\d+(?:[.,]\d+)?)")
UNIT = re.compile(
    r"\s*(%|MDhs?\b|millions? de tonnes?\b|milliards? de dirhams?\b|"
    r"tonnes?\b|portiques?\b|heures?\b|jours?\b|minutes?\b|"
    r"kilomètres?\b|km\b|EVP\b|passagers?\b|véhicules?\b|points?\b)",
    re.IGNORECASE,
)


def numeric_items(text: str) -> list[tuple[str, str | None]]:
    """Recognize numeric strings and common explicit units, excluding citation IDs."""
    text = CITATION.sub(" ", text).replace("\u202f", " ").replace("\xa0", " ")
    items = []
    for match in NUMBER.finditer(text):
        value = match.group().replace(" ", "").replace(",", ".").replace("−", "-").lstrip("+")
        unit_match = UNIT.match(text, match.end())
        unit = unit_match.group(1).lower() if unit_match else None
        if unit in {"mdh", "mdhs"}:
            unit = "mdh"
        elif unit in {"km", "kilomètre", "kilomètres"}:
            unit = "km"
        elif unit:
            unit = unit.replace("millions de tonnes", "million de tonne").replace(
                "milliards de dirhams", "milliard de dirham"
            ).rstrip("s")
        items.append((value, unit))
    return items


def numbers_in(text: str) -> list[str]:
    """Normalize numbers, retaining negative signs and ignoring citation IDs."""
    return [value for value, _ in numeric_items(text)]


def numbers_match(expected_answer: str, answer: str) -> bool | None:
    """Coverage of reference numbers and recognized explicit units, not accuracy.

    Extra values and swapped entities/periods require manual review. References
    sometimes contain optional details; this diagnostic may be overly strict.
    """
    expected = numeric_items(expected_answer)
    if not expected:
        return None
    produced = numeric_items(answer)
    return all(
        any(value == actual and (unit is None or unit == actual_unit)
            for actual, actual_unit in produced)
        for value, unit in expected
    )


def citation_coverage(question: dict, sources: list[dict]) -> float | None:
    """Fraction of expected document/page pairs cited; not entailment."""
    expected = expected_set(question)
    if not expected:
        return None
    cited = {(s["source"], s["page"]) for s in sources}
    return len(cited & expected) / len(expected)


def average(values) -> float | None:
    values = list(values)
    return mean(values) if values else None
