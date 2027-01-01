"""Safe validation and text extraction for uploaded PDF and TXT files.

Files are processed from memory. Nothing from an uploaded file is ever executed,
and the user's filename is never used to build a path on disk.
"""

from __future__ import annotations

import io
import logging
import re
from dataclasses import dataclass
from pathlib import PurePosixPath

from pypdf import PdfReader

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".pdf", ".txt"}
MAX_TOTAL_CHARS = 3_000_000  # protects memory against "decompression bomb" PDFs


class DocumentError(Exception):
    """A problem with an uploaded document; the message is safe to show to users."""


@dataclass(frozen=True)
class Page:
    """Text of one page. ``number`` starts at 1 (TXT files are a single page)."""

    number: int
    text: str


def safe_display_name(filename: str) -> str:
    """Strip folders and control characters from a filename."""
    name = PurePosixPath(str(filename).replace("\\", "/")).name
    name = re.sub(r"[\x00-\x1f\x7f<>:\"|?*`\[\]]", "_", name).strip(" .")
    if not name:
        return "document"
    if len(name) > 120:
        suffix = PurePosixPath(name).suffix[:10]
        name = name[: 120 - len(suffix)] + suffix
    return name


def file_extension(filename: str) -> str:
    return PurePosixPath(safe_display_name(filename)).suffix.lower()


def validate_upload(filename: str, data: bytes, max_file_mb: int) -> str:
    """Check type and size. Returns the lower-case extension."""
    extension = file_extension(filename)
    if extension not in SUPPORTED_EXTENSIONS:
        raise DocumentError("Unsupported file type. Please upload a PDF or TXT file.")
    if not data:
        raise DocumentError("This file is empty.")
    if len(data) > max_file_mb * 1024 * 1024:
        raise DocumentError(f"This file is larger than the {max_file_mb} MB limit.")
    # Check the content, not only the name: a renamed .exe must not pass as a PDF.
    if extension == ".pdf" and b"%PDF-" not in data[:1024]:
        raise DocumentError("This is not a valid PDF file (it may be corrupted or renamed).")
    return extension


def _decode_text(data: bytes) -> str:
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        try:
            return data.decode("utf-16")
        except UnicodeDecodeError as error:
            raise DocumentError("This text file is damaged and cannot be read.") from error
    if b"\x00" in data:
        raise DocumentError("This looks like a binary file, not a text file.")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        # Common encoding of older Windows text files.
        return data.decode("cp1252", errors="replace")


def _extract_pdf(data: bytes, max_pages: int) -> list[Page]:
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted and not reader.decrypt(""):
            raise DocumentError("This PDF is password protected. Remove the password and try again.")
        page_count = len(reader.pages)
        if page_count > max_pages:
            raise DocumentError(f"This PDF has {page_count} pages; the limit is {max_pages}.")
        pages: list[Page] = []
        total = failed = 0
        for number, page in enumerate(reader.pages, start=1):
            try:
                text = page.extract_text() or ""
            except Exception:  # one damaged page should not reject the whole document
                logger.warning("Could not read PDF page %s", number, exc_info=True)
                failed += 1
                continue
            total += len(text)
            if total > MAX_TOTAL_CHARS:
                raise DocumentError("This document contains too much text. Split it into smaller files.")
            pages.append(Page(number, text))
    except DocumentError:
        raise
    except Exception as error:  # pypdf raises many different types for broken files
        logger.warning("PDF parsing failed", exc_info=True)
        raise DocumentError("This PDF appears to be corrupted and cannot be read.") from error

    if failed and not any(p.text.strip() for p in pages):
        raise DocumentError("This PDF appears to be corrupted and cannot be read.")
    if not any(p.text.strip() for p in pages):
        raise DocumentError(
            "No text was found. This PDF is probably scanned images; run OCR on it first."
        )
    return pages


def extract_pages(filename: str, data: bytes, max_file_mb: int = 20, max_pages: int = 1000) -> list[Page]:
    """Validate a file and return its text page by page."""
    extension = validate_upload(filename, data, max_file_mb)
    if extension == ".pdf":
        return _extract_pdf(data, max_pages)
    text = _decode_text(data)
    if not text.strip():
        raise DocumentError("This file contains no readable text.")
    if len(text) > MAX_TOTAL_CHARS:
        raise DocumentError("This document contains too much text. Split it into smaller files.")
    return [Page(1, text)]
