"""Post-install check: embedding model, Ollama connection and memory."""

import ctypes
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import AppConfig, load_settings  # noqa: E402
from src.embeddings import EmbeddingError, SentenceTransformerEmbeddings  # noqa: E402
from src.ollama_service import OllamaService  # noqa: E402


def total_ram_gb() -> float | None:
    if os.name != "nt":
        return None

    class MemoryStatus(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
            (name, ctypes.c_ulonglong)
            for name in ("total", "free", "page_total", "page_free", "virt", "virt_free", "extended")
        ]

    status = MemoryStatus()
    status.length = ctypes.sizeof(status)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
    return status.total / 1024**3


def main() -> int:
    config = AppConfig.from_env()
    model = load_settings(config).model
    print(f"Python: {sys.version.split()[0]}")
    if ram := total_ram_gb():
        print(f"Memory: {ram:.1f} GB")
        if ram < 7.5:
            print("  Less than 8 GB RAM: consider the smaller model 'llama3.2:1b'.")
    try:
        SentenceTransformerEmbeddings(config.embedding_model).embed_query("test")
        print(f"Embedding model: OK ({config.embedding_model})")
    except EmbeddingError as error:
        print(f"Embedding model: FAILED - {error}")
        return 1
    status = OllamaService(config.ollama_host).status()
    if not status.connected:
        print(f"Ollama: NOT REACHABLE at {config.ollama_host}")
    elif status.has_model(model):
        print(f"Ollama: connected, model '{model}' is installed")
    else:
        print(f"Ollama: connected, model '{model}' is MISSING - run: ollama pull {model}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
