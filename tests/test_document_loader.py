import io

import pytest
from pypdf import PdfReader, PdfWriter

from src.document_loader import DocumentError, extract_pages, safe_display_name
from tests.conftest import make_pdf


def test_pdf_extraction_keeps_page_numbers():
    pages = extract_pages("report.pdf", make_pdf(["Alpha on page one", "Beta on page two"]))
    assert [p.number for p in pages] == [1, 2]
    assert "Alpha" in pages[0].text and "Beta" in pages[1].text


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "utf-16"])
def test_txt_extraction(encoding):
    pages = extract_pages("notes.TXT", "Hello\nសួស្តី".encode(encoding))
    assert pages[0].number == 1
    assert pages[0].text == "Hello\nសួស្តី"


def test_txt_windows_encoding():
    assert extract_pages("a.txt", "café".encode("cp1252"))[0].text == "café"


@pytest.mark.parametrize(
    ("name", "data", "message"),
    [
        ("empty.txt", b"", "empty"),
        ("blank.txt", b"   \n\n  ", "no readable text"),
        ("binary.txt", b"MZ\x00\x01\x02", "binary"),
        ("fake.pdf", b"this is not a pdf", "not a valid PDF"),
        ("broken.pdf", b"%PDF-1.7\ngarbage", "corrupted"),
        ("script.exe", b"MZ", "Unsupported file type"),
        ("scan.pdf", make_pdf(["", ""]), "OCR"),
    ],
)
def test_bad_files_give_clear_errors(name, data, message):
    with pytest.raises(DocumentError, match=message):
        extract_pages(name, data)


def test_password_protected_pdf():
    writer = PdfWriter(clone_from=PdfReader(io.BytesIO(make_pdf(["secret"]))))
    writer.encrypt("password")
    buffer = io.BytesIO()
    writer.write(buffer)
    with pytest.raises(DocumentError, match="password"):
        extract_pages("locked.pdf", buffer.getvalue())


def test_size_and_page_limits():
    with pytest.raises(DocumentError, match="larger than"):
        extract_pages("big.txt", b"a" * (1024 * 1024 + 1), max_file_mb=1)
    with pytest.raises(DocumentError, match="limit"):
        extract_pages("long.pdf", make_pdf(["a", "b", "c"]), max_pages=2)


def test_filenames_cannot_escape_folders():
    assert safe_display_name("..\\..\\Windows\\evil.txt") == "evil.txt"
    assert safe_display_name("../../etc/passwd") == "passwd"
    assert "`" not in safe_display_name("a`b<script>.txt")
