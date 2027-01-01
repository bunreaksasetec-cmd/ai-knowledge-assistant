"""Persistent ChromaDB storage and semantic similarity search."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

import chromadb
from chromadb.config import Settings as ChromaSettings
from langchain_core.embeddings import Embeddings

from src.text_processor import Chunk

BATCH_SIZE = 64


@dataclass(frozen=True)
class RetrievedChunk:
    id: str
    text: str
    doc_id: str
    doc_name: str
    page: int
    chunk_index: int
    similarity: float  # cosine similarity: 1.0 means identical meaning


def collection_name(embedding_model: str) -> str:
    """One collection per embedding model, so vectors from different models never mix."""
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", embedding_model.split("/")[-1]).strip("-").lower()[:40]
    digest = hashlib.sha256(embedding_model.encode()).hexdigest()[:8]
    return f"kb-{slug or 'model'}-{digest}"


class VectorStore:
    def __init__(self, persist_dir: Path, embeddings: Embeddings, embedding_model: str) -> None:
        persist_dir.mkdir(parents=True, exist_ok=True)
        self.embeddings = embeddings
        self._client = chromadb.PersistentClient(
            path=str(persist_dir), settings=ChromaSettings(anonymized_telemetry=False)
        )
        self._collection = self._client.get_or_create_collection(
            name=collection_name(embedding_model),
            metadata={"hnsw:space": "cosine"},
            embedding_function=None,  # we always supply vectors ourselves
        )

    def add(self, chunks: list[Chunk]) -> None:
        """Embed and store chunks in batches. Re-adding the same IDs overwrites them."""
        for start in range(0, len(chunks), BATCH_SIZE):
            batch = chunks[start : start + BATCH_SIZE]
            texts = [c.text for c in batch]
            self._collection.upsert(
                ids=[c.id for c in batch],
                documents=texts,
                metadatas=[c.metadata for c in batch],
                embeddings=self.embeddings.embed_documents(texts),
            )

    def delete(self, doc_id: str) -> None:
        self._collection.delete(where={"doc_id": doc_id})

    def count(self, doc_id: str | None = None) -> int:
        if doc_id is None:
            return self._collection.count()
        return len(self._collection.get(where={"doc_id": doc_id}, include=[])["ids"])

    @staticmethod
    def _to_chunk(chunk_id: str, text: str, meta: dict, similarity: float) -> RetrievedChunk:
        return RetrievedChunk(
            id=chunk_id,
            text=text,
            doc_id=meta["doc_id"],
            doc_name=meta["doc_name"],
            page=int(meta["page"]),
            chunk_index=int(meta["chunk_index"]),
            similarity=similarity,
        )

    def search(
        self, query: str, top_k: int, doc_ids: list[str], threshold: float = 0.0
    ) -> list[RetrievedChunk]:
        """Return up to ``top_k`` chunks from ``doc_ids`` scoring at least ``threshold``."""
        if not query.strip() or not doc_ids or self._collection.count() == 0:
            return []
        result = self._collection.query(
            query_embeddings=[self.embeddings.embed_query(query)],
            n_results=top_k,
            where={"doc_id": {"$in": list(doc_ids)}},
            include=["documents", "metadatas", "distances"],
        )
        found = [
            self._to_chunk(chunk_id, text, meta, 1.0 - float(distance))
            for chunk_id, text, meta, distance in zip(
                result["ids"][0], result["documents"][0], result["metadatas"][0], result["distances"][0]
            )
        ]
        return [c for c in found if c.similarity >= threshold]

    def sample(self, doc_id: str, limit: int) -> list[RetrievedChunk]:
        """Evenly spaced chunks across one document (used for "summarise" questions)."""
        total = self.count(doc_id)
        if total == 0 or limit <= 0:
            return []
        limit = min(limit, total)
        step = total / limit
        ids = [f"{doc_id}:{int(i * step)}" for i in range(limit)]
        result = self._collection.get(ids=ids, include=["documents", "metadatas"])
        chunks = [
            self._to_chunk(chunk_id, text, meta, 0.0)
            for chunk_id, text, meta in zip(result["ids"], result["documents"], result["metadatas"])
        ]
        return sorted(chunks, key=lambda c: c.chunk_index)
