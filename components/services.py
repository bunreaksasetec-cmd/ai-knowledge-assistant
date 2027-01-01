"""Shared objects used by every page (created once and cached by Streamlit)."""

from __future__ import annotations

from dataclasses import dataclass

import streamlit as st

from src.config import AppConfig, Settings, load_settings
from src.embeddings import SentenceTransformerEmbeddings
from src.library import DocumentLibrary
from src.ollama_service import OllamaService, OllamaStatus
from src.rag_pipeline import RAGPipeline
from src.vector_store import VectorStore


@dataclass
class Services:
    config: AppConfig
    library: DocumentLibrary
    ollama: OllamaService
    pipeline: RAGPipeline


@st.cache_resource(show_spinner="Starting the knowledge base...")
def get_services() -> Services:
    config = AppConfig.from_env()
    embeddings = SentenceTransformerEmbeddings(config.embedding_model)
    store = VectorStore(config.chroma_dir, embeddings, config.embedding_model)
    ollama = OllamaService(config.ollama_host, config.num_ctx)
    return Services(
        config=config,
        library=DocumentLibrary(config, store),
        ollama=ollama,
        # Roughly 2 characters of excerpt per context token leaves room for the rest.
        pipeline=RAGPipeline(store, ollama.chat_model, max_context_chars=config.num_ctx * 2),
    )


@st.cache_data(ttl=5, show_spinner=False)
def ollama_status(host: str) -> OllamaStatus:
    return OllamaService(host).status()


def current_settings() -> Settings:
    return load_settings(get_services().config)
