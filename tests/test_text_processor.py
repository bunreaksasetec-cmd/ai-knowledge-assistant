import pytest

from src.config import Settings
from src.document_loader import Page
from src.text_processor import chunk_pages, clean_text


def test_clean_text():
    assert clean_text("Docu-\nment   with\u00a0spaces\x00\r\n\r\n\r\n\r\nEnd ") == "Document with spaces\n\nEnd"


def test_chunking_respects_size_overlap_and_metadata():
    text = " ".join(f"word{i}" for i in range(300))
    chunks = chunk_pages([Page(3, text)], "abc", "file.txt", chunk_size=200, chunk_overlap=50)
    assert len(chunks) > 5
    assert all(len(c.text) <= 200 for c in chunks)
    assert chunks[0].id == "abc:0"
    assert chunks[1].metadata == {"doc_id": "abc", "doc_name": "file.txt", "page": 3, "chunk_index": 1}
    # Neighbouring chunks share some words because of the overlap.
    assert set(chunks[0].text.split()) & set(chunks[1].text.split())


def test_chunks_never_cross_pages():
    chunks = chunk_pages([Page(1, "first page"), Page(2, "second page")], "d", "f.pdf", 500, 50)
    assert [(c.text, c.metadata["page"]) for c in chunks] == [("first page", 1), ("second page", 2)]


def test_empty_document_produces_no_chunks():
    assert chunk_pages([Page(1, "  \n ")], "d", "f.txt", 500, 50) == []
    assert chunk_pages([], "d", "f.txt", 500, 50) == []


@pytest.mark.parametrize(("size", "overlap"), [(0, 0), (100, 100), (100, -1)])
def test_invalid_chunk_arguments(size, overlap):
    with pytest.raises(ValueError):
        chunk_pages([Page(1, "text")], "d", "f.txt", size, overlap)


@pytest.mark.parametrize(
    "changes",
    [{"top_k": 0}, {"top_k": 2.5}, {"chunk_size": 100}, {"chunk_overlap": 450, "chunk_size": 800},
     {"temperature": 2.0}, {"similarity_threshold": -0.1}, {"model": " "}],
)
def test_settings_validation_rejects_bad_values(changes):
    assert Settings(**changes).validate()


def test_default_settings_are_valid():
    assert Settings().validate() == []
