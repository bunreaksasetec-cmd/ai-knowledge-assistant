"""Document management and retrieval against a real (temporary) ChromaDB."""

from src.config import Settings, load_settings, save_settings
from src.library import DocumentLibrary
from tests.conftest import make_pdf

CATS = b"Cats are small carnivorous mammals. Cats purr and hunt mice."
ROCKETS = b"Rockets use liquid fuel engines to reach orbit around the Earth."


def test_add_retrieve_and_remove(library, store, settings):
    assert library.add("cats.txt", CATS, settings).status == "indexed"
    assert library.add("rockets.txt", ROCKETS, settings).status == "indexed"
    assert library.total_chunks() == store.count() == 2

    found = store.search("rocket fuel engines orbit", 2, library.active_ids())
    assert found[0].doc_name == "rockets.txt" and found[0].page == 1

    rockets = next(d for d in library.documents() if d.name == "rockets.txt")
    library.remove(rockets.doc_id)
    assert store.count() == 1 and len(library.documents()) == 1
    assert not list(library.config.documents_dir.glob(f"{rockets.doc_id}*"))


def test_duplicates_are_not_indexed_twice(library, store, settings):
    library.add("cats.txt", CATS, settings)
    assert library.add("same-content-other-name.txt", CATS, settings).status == "duplicate"
    assert store.count() == 1


def test_inactive_documents_are_not_searched(library, store, settings):
    library.add("cats.txt", CATS, settings)
    library.set_active(library.documents()[0].doc_id, False)
    assert library.active_ids() == []
    assert store.search("cats", 3, library.active_ids()) == []


def test_similarity_threshold_filters(library, store, settings):
    library.add("cats.txt", CATS, settings)
    assert store.search("quarterly financial revenue", 3, library.active_ids(), threshold=0.5) == []


def test_empty_and_broken_uploads_are_reported(library, settings):
    for name, data in [("e.txt", b""), ("b.pdf", b"%PDF-1.4 junk"), ("s.pdf", make_pdf([""]))]:
        result = library.add(name, data, settings)
        assert result.status == "failed" and result.message
    assert library.documents() == []


def test_library_and_vectors_persist(config, library, store, settings):
    library.add("guide.pdf", make_pdf(["Penguins live in Antarctica"]), settings)
    library.record_question()
    reopened = DocumentLibrary(config, store)
    assert reopened.documents()[0].name == "guide.pdf"
    assert reopened.questions_asked == 1


def test_reindex_applies_new_chunk_size(library, settings):
    library.add("long.txt", b"sentence about testing. " * 100, settings)
    before = library.total_chunks()
    results = library.reindex_all(Settings(chunk_size=200, chunk_overlap=20))
    assert results[0].status == "indexed"
    assert library.total_chunks() > before


def test_settings_are_saved_and_reloaded(config):
    save_settings(config, Settings(top_k=7, temperature=0.5))
    assert load_settings(config).top_k == 7
    config.settings_file.write_text("not json")
    assert load_settings(config) == Settings()
