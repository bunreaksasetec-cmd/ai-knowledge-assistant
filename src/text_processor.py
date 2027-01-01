"""Text cleaning and chunking."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.document_loader import Page


@dataclass(frozen=True)
class Chunk:
    """A small piece of a document plus the metadata needed to cite it."""

    id: str
    text: str
    metadata: dict


def clean_text(text: str) -> str:
    """Normalise characters and whitespace while keeping paragraph breaks."""
    text = unicodedata.normalize("NFKC", text).replace("\r\n", "\n").replace("\r", "\n")
    # Remove control characters, but keep newlines and tabs.
    text = re.sub(r"[^\S\n\t]|[\x00-\x08\x0b-\x1f\x7f]", " ", text)
    # Re-join words split by a hyphen at the end of a line ("docu-\nment").
    text = re.sub(r"(?<=[a-z])-\n(?=[a-z])", "", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" ?\n ?", "\n", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def chunk_pages(
    pages: list[Page], doc_id: str, doc_name: str, chunk_size: int, chunk_overlap: int
) -> list[Chunk]:
    """Split each page separately so every chunk has exactly one page number."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not 0 <= chunk_overlap < chunk_size:
        raise ValueError("chunk_overlap must be at least 0 and smaller than chunk_size")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        keep_separator="end",
    )
    chunks: list[Chunk] = []
    for page in pages:
        for piece in splitter.split_text(clean_text(page.text)):
            if not piece.strip():
                continue
            index = len(chunks)
            chunks.append(
                Chunk(
                    id=f"{doc_id}:{index}",
                    text=piece,
                    metadata={
                        "doc_id": doc_id,
                        "doc_name": doc_name,
                        "page": page.number,
                        "chunk_index": index,
                    },
                )
            )
    return chunks
