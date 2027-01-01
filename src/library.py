"""Document management: upload, duplicate detection, removal and usage statistics.

``registry.json`` is the list of documents; ChromaDB holds their chunks; the
original files are stored under a content-hash name (never the user's filename).
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
from dataclasses import asdict, dataclass
from datetime import datetime, timezone

from src.config import AppConfig, Settings, write_json_atomic
from src.document_loader import DocumentError, extract_pages, safe_display_name, validate_upload
from src.text_processor import chunk_pages
from src.vector_store import VectorStore

logger = logging.getLogger(__name__)


@dataclass
class DocumentRecord:
    doc_id: str
    name: str
    extension: str
    size_bytes: int
    pages: int
    chunks: int
    chunk_size: int
    chunk_overlap: int
    uploaded_at: str
    active: bool = True


@dataclass(frozen=True)
class IngestResult:
    name: str
    status: str  # "indexed", "duplicate" or "failed"
    message: str


class DocumentLibrary:
    def __init__(self, config: AppConfig, store: VectorStore) -> None:
        self.config = config
        self.store = store
        self._lock = threading.RLock()
        config.documents_dir.mkdir(parents=True, exist_ok=True)
        self._records: dict[str, DocumentRecord] = {}
        self.questions_asked = 0
        self._load()

    # ----- persistence -------------------------------------------------
    def _load(self) -> None:
        path = self.config.registry_file
        if not path.exists():
            return
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            self.questions_asked = int(payload.get("questions_asked", 0))
            for item in payload.get("documents", []):
                record = DocumentRecord(**item)
                self._records[record.doc_id] = record
        except (OSError, ValueError, TypeError, AttributeError):
            # Keep a copy for inspection instead of silently overwriting it.
            logger.error("Document registry is unreadable; backing it up", exc_info=True)
            path.replace(path.with_suffix(".corrupt.json"))

    def _save(self) -> None:
        write_json_atomic(
            self.config.registry_file,
            {
                "questions_asked": self.questions_asked,
                "documents": [asdict(r) for r in self._records.values()],
            },
        )

    # ----- queries -----------------------------------------------------
    def documents(self) -> list[DocumentRecord]:
        """All documents, newest first."""
        with self._lock:
            return sorted(self._records.values(), key=lambda r: r.uploaded_at, reverse=True)

    def active_ids(self) -> list[str]:
        return [r.doc_id for r in self.documents() if r.active]

    def total_chunks(self) -> int:
        return sum(r.chunks for r in self.documents())

    def _file_path(self, record: DocumentRecord):
        return self.config.documents_dir / f"{record.doc_id}{record.extension}"

    # ----- commands ----------------------------------------------------
    def add(self, filename: str, data: bytes, settings: Settings) -> IngestResult:
        """Validate, extract, chunk, embed and store one document."""
        name = safe_display_name(filename)
        try:
            extension = validate_upload(name, data, self.config.max_file_mb)
            doc_id = hashlib.sha256(data).hexdigest()[:32]
            with self._lock:
                existing = self._records.get(doc_id)
                if existing and self.store.count(doc_id) == existing.chunks:
                    return IngestResult(name, "duplicate", f"Already indexed as '{existing.name}'.")
                record = self._index(doc_id, name, extension, data, settings)
            return IngestResult(name, "indexed", f"{record.pages} page(s), {record.chunks} chunk(s).")
        except DocumentError as error:
            return IngestResult(name, "failed", str(error))
        except Exception as error:
            logger.error("Indexing failed for an uploaded document", exc_info=True)
            # Our own errors carry a safe message; hide details of anything else.
            safe = str(error) if type(error).__name__ == "EmbeddingError" else "Indexing failed. See the terminal log."
            return IngestResult(name, "failed", safe)

    def _index(self, doc_id, name, extension, data, settings) -> DocumentRecord:
        pages = extract_pages(name, data, self.config.max_file_mb, self.config.max_pages)
        chunks = chunk_pages(pages, doc_id, name, settings.chunk_size, settings.chunk_overlap)
        if not chunks:
            raise DocumentError("This file contains no readable text.")
        previous = self._records.get(doc_id)
        self.store.delete(doc_id)  # clears leftovers from an interrupted or older run
        try:
            self.store.add(chunks)
        except Exception:
            self.store.delete(doc_id)  # never leave a half-indexed document
            raise
        record = DocumentRecord(
            doc_id=doc_id,
            name=name,
            extension=extension,
            size_bytes=len(data),
            pages=len(pages),
            chunks=len(chunks),
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            uploaded_at=previous.uploaded_at if previous else datetime.now(timezone.utc).isoformat(),
            active=previous.active if previous else True,
        )
        self._file_path(record).write_bytes(data)
        self._records[doc_id] = record
        self._save()
        return record

    def remove(self, doc_id: str) -> None:
        with self._lock:
            record = self._records.get(doc_id)
            if record is None:
                return
            self.store.delete(doc_id)
            self._file_path(record).unlink(missing_ok=True)
            del self._records[doc_id]
            self._save()

    def set_active(self, doc_id: str, active: bool) -> None:
        with self._lock:
            if doc_id in self._records and self._records[doc_id].active != active:
                self._records[doc_id].active = active
                self._save()

    def reindex_all(self, settings: Settings) -> list[IngestResult]:
        """Rebuild chunks with the current chunk settings."""
        results = []
        with self._lock:
            for record in list(self._records.values()):
                try:
                    data = self._file_path(record).read_bytes()
                    new = self._index(record.doc_id, record.name, record.extension, data, settings)
                    results.append(IngestResult(record.name, "indexed", f"{new.chunks} chunk(s)."))
                except DocumentError as error:
                    results.append(IngestResult(record.name, "failed", str(error)))
                except Exception:
                    logger.error("Re-indexing failed", exc_info=True)
                    results.append(IngestResult(record.name, "failed", "Re-indexing failed. Upload it again."))
        return results

    def record_question(self) -> None:
        with self._lock:
            self.questions_asked += 1
            self._save()
