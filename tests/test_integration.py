"""Real embedding model and real Ollama. Skipped automatically when unavailable."""

import pytest

from src.config import AppConfig, Settings
from src.embeddings import EmbeddingError, SentenceTransformerEmbeddings
from src.library import DocumentLibrary
from src.ollama_service import OllamaService
from src.prompts import NOT_FOUND_MESSAGE
from src.rag_pipeline import RAGPipeline
from src.vector_store import VectorStore

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def real(tmp_path_factory):
    env = AppConfig.from_env()
    embeddings = SentenceTransformerEmbeddings(env.embedding_model)
    try:
        embeddings.embed_query("warm up")
    except EmbeddingError:
        pytest.skip("embedding model is not downloaded")
    config = AppConfig(**{**env.__dict__, "data_dir": tmp_path_factory.mktemp("data")})
    store = VectorStore(config.chroma_dir, embeddings, config.embedding_model)
    library = DocumentLibrary(config, store)
    settings = Settings(model=config.default_model, temperature=0.0)
    library.add("handbook.txt", b"The office opens at 8:30 AM. Employees get 18 days of annual leave.", settings)
    library.add("menu.txt", b"The cafeteria serves noodle soup and fried rice for lunch.", settings)
    return config, store, library, settings


def test_semantic_search_understands_meaning(real):
    _, store, library, settings = real
    found = store.search("How much vacation do staff have?", 2, library.active_ids())
    assert found[0].doc_name == "handbook.txt"


def test_real_llm_answers_from_documents(real):
    config, store, library, settings = real
    ollama = OllamaService(config.ollama_host, config.num_ctx)
    if not ollama.status().has_model(settings.model):
        pytest.skip("Ollama or the model is not available")
    pipeline = RAGPipeline(store, ollama.chat_model)
    answer = pipeline.answer("How many days of annual leave do employees get?", [], settings, library.active_ids())
    assert "18" in answer.text and answer.sources
    unknown = pipeline.answer("What is the CEO's home address?", [], settings, library.active_ids())
    assert NOT_FOUND_MESSAGE.split(" in ")[0].lower() in unknown.text.lower()
