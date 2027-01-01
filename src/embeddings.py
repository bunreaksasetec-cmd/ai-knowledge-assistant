"""Sentence Transformers embeddings behind LangChain's ``Embeddings`` interface.

The same object is used for indexing documents and for embedding questions, so
both always live in the same vector space.
"""

from __future__ import annotations

import logging
import threading

from langchain_core.embeddings import Embeddings

logger = logging.getLogger(__name__)


class EmbeddingError(Exception):
    """The embedding model could not be loaded."""


class SentenceTransformerEmbeddings(Embeddings):
    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self._model = None
        self._lock = threading.Lock()

    def _load(self):
        with self._lock:
            if self._model is None:
                try:
                    from sentence_transformers import SentenceTransformer

                    try:
                        # Use the downloaded copy when possible so the app works offline.
                        self._model = SentenceTransformer(self.model_name, local_files_only=True, device="cpu")
                    except Exception:
                        logger.info("Downloading embedding model %s", self.model_name)
                        self._model = SentenceTransformer(self.model_name, device="cpu")
                except Exception as error:
                    logger.error("Embedding model failed to load", exc_info=True)
                    raise EmbeddingError(
                        f"Could not load the embedding model '{self.model_name}'. "
                        "Connect to the internet once so it can be downloaded."
                    ) from error
        return self._model

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        model = self._load()
        return model.encode(texts, normalize_embeddings=True, show_progress_bar=False).tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]
