"""Shared fixtures. Unit tests use a fake embedding model so they run fast and offline."""

import hashlib
import math
import re

import pytest
from langchain_core.embeddings import Embeddings

from src.config import AppConfig, Settings
from src.library import DocumentLibrary
from src.vector_store import VectorStore


class FakeEmbeddings(Embeddings):
    """Deterministic bag-of-words vectors: texts sharing words are similar."""

    SIZE = 256

    def _vector(self, text):
        vector = [0.0] * self.SIZE
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            vector[int(hashlib.md5(word.encode()).hexdigest(), 16) % self.SIZE] += 1.0
        norm = math.sqrt(sum(v * v for v in vector))
        if norm == 0:
            vector[0] = norm = 1.0
        return [v / norm for v in vector]

    def embed_documents(self, texts):
        return [self._vector(t) for t in texts]

    def embed_query(self, text):
        return self._vector(text)


def make_pdf(pages: list[str]) -> bytes:
    """Build a small valid PDF with one line of text per page ("" gives a blank page)."""
    objects = ["<< /Type /Catalog /Pages 2 0 R >>", "", "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    kids = []
    for text in pages:
        safe = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream = f"BT /F1 12 Tf 50 750 Td ({safe}) Tj ET" if text else ""
        page_id = len(objects) + 1
        kids.append(f"{page_id} 0 R")
        objects.append(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {page_id + 1} 0 R >>"
        )
        objects.append(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream")
    objects[1] = f"<< /Type /Pages /Kids [{' '.join(kids)}] /Count {len(kids)} >>"

    body = b"%PDF-1.4\n"
    offsets = []
    for number, obj in enumerate(objects, start=1):
        offsets.append(len(body))
        body += f"{number} 0 obj\n{obj}\nendobj\n".encode("latin-1")
    xref = len(body)
    table = f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n"
    table += "".join(f"{o:010d} 00000 n \n" for o in offsets)
    return body + (table + f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF").encode()


@pytest.fixture
def config(tmp_path):
    return AppConfig(
        ollama_host="http://localhost:11434",
        embedding_model="fake-model",
        default_model="llama3.2",
        data_dir=tmp_path,
        max_file_mb=1,
        max_pages=50,
        num_ctx=4096,
    )


@pytest.fixture
def store(config):
    return VectorStore(config.chroma_dir, FakeEmbeddings(), config.embedding_model)


@pytest.fixture
def library(config, store):
    return DocumentLibrary(config, store)


@pytest.fixture
def settings():
    return Settings(similarity_threshold=0.2)
