from dataclasses import dataclass
from pathlib import Path
import re
import pymupdf


@dataclass(frozen=True)
class DocumentPage:
    source: str
    page: int | None
    text: str


def clean_text(text: str) -> str:
    text = text.replace("\x00", "")
    return re.sub(r"\s+", " ", text).strip()


def load_pdf(path: Path) -> list[DocumentPage]:
    pages = []

    with pymupdf.open(path) as document:
        if document.needs_pass:
            raise ValueError(f"Password-protected PDF: {path.name}")

        for number, page in enumerate(document, start=1):
            text = clean_text(page.get_text())

            if text:
                pages.append(
                    DocumentPage(
                        source=path.name,
                        page=number,
                        text=text,
                    )
                )

    return pages


def load_txt(path: Path) -> list[DocumentPage]:
    text = clean_text(path.read_text(encoding="utf-8"))

    if not text:
        return []

    return [
        DocumentPage(
            source=path.name,
            page=None,
            text=text,
        )
    ]


def load_document(path: str | Path) -> list[DocumentPage]:
    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(path)

    suffix = path.suffix.lower()

    if suffix == ".pdf":
        pages = load_pdf(path)
    elif suffix == ".txt":
        pages = load_txt(path)
    else:
        raise ValueError(f"Unsupported file format: {suffix}")

    if not pages:
        raise ValueError(f"No extractable text: {path.name}")

    return pages
