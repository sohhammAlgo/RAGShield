"""Character-based chunking with overlap; preserves page numbers and chunk indices."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    index: int
    page: int | None
    text: str


def chunk_pages(pages: list[tuple[int | None, str]], size: int, overlap: int) -> list[Chunk]:
    if size <= 0 or not 0 <= overlap < size:
        raise ValueError("require size > 0 and 0 <= overlap < size")
    chunks: list[Chunk] = []
    for page, raw in pages:
        text = raw.replace("\r\n", "\n").strip()
        start = 0
        while start < len(text):
            end = min(start + size, len(text))
            if end < len(text):  # prefer breaking on whitespace in the back half
                cut = max(text.rfind(" ", start + size // 2, end), text.rfind("\n", start + size // 2, end))
                if cut > start:
                    end = cut
            piece = text[start:end].strip()
            if piece:
                chunks.append(Chunk(index=len(chunks), page=page, text=piece))
            if end >= len(text):
                break
            start = end - overlap if end - overlap > start else end
    return chunks
