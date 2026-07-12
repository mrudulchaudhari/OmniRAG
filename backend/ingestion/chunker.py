"""Simple sliding-window text chunker (character based, word-boundary aware)."""
from typing import List
from backend.config import settings


def chunk_text(text: str, chunk_size: int = None, overlap: int = None) -> List[str]:
    chunk_size = chunk_size or settings.CHUNK_SIZE
    overlap = overlap or settings.CHUNK_OVERLAP

    text = " ".join(text.split())  # normalize whitespace
    if not text:
        return []

    words = text.split(" ")
    chunks = []
    start = 0
    # Rough word-based windowing calibrated so avg word ~5 chars maps to char chunk_size
    words_per_chunk = max(20, chunk_size // 5)
    words_overlap = max(0, overlap // 5)

    while start < len(words):
        end = min(start + words_per_chunk, len(words))
        chunk = " ".join(words[start:end])
        if chunk.strip():
            chunks.append(chunk.strip())
        if end == len(words):
            break
        start = end - words_overlap

    return chunks
