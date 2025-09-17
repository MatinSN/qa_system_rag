import re
from typing import List

from app.core.config import settings


def clean_text(text: str) -> str:
    # Basic cleanup for whitespace and control chars
    text = re.sub(r"\s+", " ", text).strip()
    return text


def chunk_text(text: str, chunk_size: int | None = None, overlap: int | None = None) -> List[str]:
    cs = chunk_size or settings.CHUNK_SIZE
    ov = overlap or settings.CHUNK_OVERLAP
    text = clean_text(text)
    chunks: List[str] = []
    start = 0
    while start < len(text):
        end = min(start + cs, len(text))
        chunks.append(text[start:end])
        if end == len(text):
            break
        start = end - ov  # overlap
        if start < 0:
            start = 0
    return chunks