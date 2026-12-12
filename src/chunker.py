import hashlib
import re
from dataclasses import dataclass

from src.config import CHUNK_OVERLAP, CHUNK_SIZE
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
        chunk_size=CHUNK_SIZE,
        overlap=CHUNK_OVERLAP,
    ):
        if chunk_size <= 0 or not 0 <= overlap < chunk_size:
            raise ValueError("Invalid chunk size or overlap")

        self.tokenizer = tokenizer
        self.chunk_size = chunk_size
        self.overlap = overlap

    def count_tokens(self, text):
        return len(self.tokenizer.encode(
            text,
            add_special_tokens=False,
            verbose=False,
        ))

    def split_long_sentence(self, sentence):
        tokens = self.tokenizer.encode(
            sentence,
            add_special_tokens=False,
            verbose=False,
        )

        parts = []
        start = 0

        while start < len(tokens):
            end = min(start + self.chunk_size, len(tokens))

            text = self.tokenizer.decode(
                tokens[start:end],
                skip_special_tokens=True,
            ).strip()

            while self.count_tokens(text) > self.chunk_size:
                end -= 1
                text = self.tokenizer.decode(
                    tokens[start:end],
                    skip_special_tokens=True,
                ).strip()

            parts.append(text)

            if end == len(tokens):
                break

            start = max(start + 1, end - self.overlap)

        return parts

    def split(self, page: DocumentPage) -> list[Chunk]:
        if not page.text.strip():
            return []

        sentences = re.split(
            r"(?<=[.!?])\s+",
            page.text.strip(),
        )

        parts = []

        for sentence in sentences:
            if self.count_tokens(sentence) > self.chunk_size:
                parts.extend(self.split_long_sentence(sentence))
            elif sentence.strip():
                parts.append(sentence)

        texts = []
        current = []

        for part in parts:
            candidate = " ".join(current + [part])

            if self.count_tokens(candidate) <= self.chunk_size:
                current.append(part)
                continue

            texts.append(" ".join(current))

            # Keep complete sentences for the overlap.
            previous = []

            for item in reversed(current):
                candidate = [item] + previous

                if self.count_tokens(" ".join(candidate)) > self.overlap:
                    break

                previous = candidate

            if self.count_tokens(" ".join(previous + [part])) > self.chunk_size:
                previous = []

            current = previous + [part]

        if current:
            texts.append(" ".join(current))

        chunks = []

        for index, text in enumerate(texts):
            identifier = (
                f"{page.source}:{page.page}:{index}:{text}"
            )

            chunk_id = hashlib.sha256(
                identifier.encode()
            ).hexdigest()[:16]

            chunks.append(Chunk(
                id=chunk_id,
                source=page.source,
                page=page.page,
                text=text,
                token_count=self.count_tokens(text),
            ))

        return chunks

    def split_documents(self, pages):
        return [
            chunk
            for page in pages
            for chunk in self.split(page)
        ]