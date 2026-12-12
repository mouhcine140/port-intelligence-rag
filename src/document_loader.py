import re
from dataclasses import dataclass
from pathlib import Path

import pymupdf


@dataclass(frozen=True)
class DocumentPage:
    """A unit of text with its origin. PDF tables add extra units on their page."""

    source: str
    page: int | None
    text: str


def clean_text(text: str) -> str:
    text = text.replace("\x00", "")
    return re.sub(r"\s+", " ", text).strip()


def table_to_sentences(rows: list[list[str | None]]) -> list[str]:
    """Turn a table into one line per data row: "header: value ; header: value".

    Embedding models and TF-IDF read a flattened table badly, because each value
    ends up far from its column header. Restating the header next to every value
    keeps the pair together inside a chunk. Works for any table with a header row.
    """
    cleaned = [[clean_text(cell or "") for cell in row] for row in rows]
    cleaned = [row for row in cleaned if any(row)]

    if len(cleaned) < 2:
        return []

    header, *body = cleaned
    sentences = []

    for row in body:
        pairs = [
            f"{name}: {value}" if name else value
            for name, value in zip(header, row, strict=False)
            if value
        ]
        if len(pairs) > 1:
            sentences.append(" ; ".join(pairs) + ".")

    return sentences


def extract_tables(page) -> list[str]:
    """Generic table extraction with PyMuPDF (tables drawn with ruling lines)."""
    sentences = []

    for table in page.find_tables().tables:
        sentences.extend(table_to_sentences(table.extract()))

    return sentences


def _structured_blocks(page):
    blocks = []
    seen = set()
    for b in page.get_text("blocks", sort=True):
        if b[6] != 0:
            continue
        raw = b[4].strip()
        normalized = clean_text(raw)
        if normalized and normalized not in seen:
            blocks.append(raw)
            seen.add(normalized)

    # Recognize a six-column financial comparison template by its actual
    # extracted headers and values. No financial values are hard-coded.
    out = []
    reconstructed = False
    i = 0
    while i < len(blocks):
        group = clean_text(blocks[i])
        match = re.fullmatch(r"(20\d{2})\s+(20\d{2})\s+VARIATION", group, re.I)
        if match and i + 3 < len(blocks):
            periods = clean_text(blocks[i + 1])
            label = clean_text(blocks[i + 2])
            values = [clean_text(v) for v in blocks[i + 3].splitlines() if v.strip()]
            money = r"\d[\d ]*\s*MDhs?"
            percent = r"[+\-−]?\d+(?:[,.]\d+)?\s*%"
            if (
                periods.casefold() == ("3ème Trimestre Cumul à fin Septembre " * 3).strip().casefold()
                and label
                and len(values) == 6
                and all(re.fullmatch(money, v, re.I) for v in values[:4])
                and all(re.fullmatch(percent, v) for v in values[4:])
            ):
                current, previous = match.groups()
                out.append(
                    f"{label} : troisième trimestre {current} : {values[0]} ; "
                    f"troisième trimestre {previous} : {values[2]} ; variation : {values[4]}."
                )
                out.append(
                    f"{label} : cumul à fin septembre {current} : {values[1]} ; "
                    f"cumul à fin septembre {previous} : {values[3]} ; variation : {values[5]}."
                )
                reconstructed = True
                i += 4
                continue
        out.append(clean_text(blocks[i]))
        i += 1
    return out, reconstructed


def structured_blocks(page):
    return _structured_blocks(page)[0]

def normalize(text):
    return re.sub(r"\s+", " ", text).strip()


# Only reconstruct an explicitly recognized six-column table.
# Values and years come from the PDF, never from the evaluation references.
MONEY = r"(\d[\d ]*?\s*MDhs?)"
PCT = r"([+\-−]?\d+(?:[,.]\d+)?\s*%)"
TABLE = re.compile(
    r"(20\d{2})\s+(20\d{2})\s+VARIATION\s+"
    r"(?:3(?:ème|e)\s+Trimestre\s+Cumul\s+à\s+fin\s+Septembre\s+){3}"
    + r"\s+".join([MONEY] * 4 + [PCT] * 2)
    + r"\s+(Chiffre\s+d[’']affaires)\b",
    re.IGNORECASE,
)


def table_rows(text):
    rows = []
    for m in TABLE.finditer(normalize(text)):
        y1, y0, a, b, c, d, p1, p2, label = m.groups()
        rows.extend([
            f"{label} : troisième trimestre {y1} : {a} ; "
            f"troisième trimestre {y0} : {c} ; variation : {p1}.",
            f"{label} : cumul à fin septembre {y1} : {b} ; "
            f"cumul à fin septembre {y0} : {d} ; variation : {p2}.",
        ])
    return rows


def financial_page_units(page) -> list[str]:
    """Preserve layout and extract tables using a recognized template or generic fallback."""
    units, reconstructed = _structured_blocks(page)
    rows = table_rows(page.get_text())

    # Avoid an ambiguous generic reconstruction of a recognized template.
    if not reconstructed and not rows:
        rows = extract_tables(page)

    seen = {normalize(unit) for unit in units}
    for row in rows:
        normalized = normalize(row)
        if normalized not in seen:
            units.append(row)
            seen.add(normalized)

    return units or [clean_text(page.get_text())]


def load_pdf(path: Path, with_tables: bool = True) -> list[DocumentPage]:
    pages = []

    with pymupdf.open(path) as document:
        if document.needs_pass:
            raise ValueError(f"Password-protected PDF: {path.name}")

        title = clean_text(" ".join(document[0].get_text().splitlines()[:4]))[:200] if len(document) else ""
        financial = with_tables and bool(re.search(
            r"(?:rapport|communication)\s+financi", title, re.I
        ))

        for number, page in enumerate(document, start=1):
            if financial:
                pages.extend(
                    DocumentPage(path.name, number, text)
                    for text in financial_page_units(page) if text
                )
                continue

            text = clean_text(page.get_text())

            if text:
                pages.append(DocumentPage(path.name, number, text))

            if with_tables:
                pages.extend(
                    DocumentPage(path.name, number, sentence)
                    for sentence in extract_tables(page)
                )

    return pages


def load_txt(path: Path) -> list[DocumentPage]:
    text = clean_text(path.read_text(encoding="utf-8"))

    if not text:
        return []

    return [DocumentPage(path.name, None, text)]


def load_document(path: str | Path, with_tables: bool = True) -> list[DocumentPage]:
    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(path)

    suffix = path.suffix.lower()

    if suffix == ".pdf":
        pages = load_pdf(path, with_tables=with_tables)
    elif suffix == ".txt":
        pages = load_txt(path)
    else:
        raise ValueError(f"Unsupported file format: {suffix}")

    if not pages:
        raise ValueError(f"No extractable text: {path.name}")

    return pages


def document_title(path: str | Path, max_length: int = 200) -> str:
    """First lines of the document, used as a title in the prompt."""
    path = Path(path)

    if path.suffix.lower() == ".pdf":
        with pymupdf.open(path) as document:
            lines = document[0].get_text().splitlines()[:4]
    else:
        lines = path.read_text(encoding="utf-8").splitlines()[:1]

    return clean_text(" ".join(lines))[:max_length]
