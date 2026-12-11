from dataclasses import dataclass
from hashlib import sha256
from src.config import CHUNK_SIZE, CHUNK_OVERLAP
from src.document_loader import DocumentPage


@dataclass(frozen=True)
class Chunk:
    id: str
    source: str
    page: int | None
    text: str
    token_count: int


class TextChunker:
    def __init__(
        self,
        tokenizer,
        chunk_size: int = CHUNK_SIZE,
        overlap: int = CHUNK_OVERLAP,
    ):
        if chunk_size <= 0:
            raise ValueError("Chunk size must be positive")

        if not 0 <= overlap < chunk_size:
            raise ValueError("Overlap must be smaller than chunk size")

        self.tokenizer = tokenizer
        self.chunk_size = chunk_size
        self.overlap = overlap

    def split(self, page: DocumentPage) -> list[Chunk]:
        tokens = self.tokenizer.encode(
            page.text,
            add_special_tokens=False,
            truncation=False,
        )

        chunks = []
        step = self.chunk_size - self.overlap

        for start in range(0, len(tokens), step):
            end = min(start + self.chunk_size, len(tokens))
            window = tokens[start:end]

            text = self.tokenizer.decode(
                window,
                skip_special_tokens=True,
            ).strip()

            if text:
                raw_id = f"{page.source}:{page.page}:{start}:{text}"
                chunk_id = sha256(raw_id.encode()).hexdigest()[:16]

                chunks.append(
                    Chunk(
                        id=chunk_id,
                        source=page.source,
                        page=page.page,
                        text=text,
                        token_count=len(window),
                    )
                )

            if end == len(tokens):
                break

        return chunks

    def split_documents(
        self,
        pages: list[DocumentPage],
    ) -> list[Chunk]:
        return [
            chunk
            for page in pages
            for chunk in self.split(page)
        ]
