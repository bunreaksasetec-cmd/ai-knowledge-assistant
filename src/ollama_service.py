"""Connection to the local Ollama server."""

from __future__ import annotations

from dataclasses import dataclass, field

import httpx
from langchain_ollama import ChatOllama


class OllamaError(Exception):
    """A problem talking to Ollama; the message is safe to show to users."""


@dataclass(frozen=True)
class OllamaStatus:
    connected: bool
    models: list[str] = field(default_factory=list)

    def has_model(self, name: str) -> bool:
        wanted = name if ":" in name else f"{name}:latest"
        return wanted in {m if ":" in m else f"{m}:latest" for m in self.models}


class OllamaService:
    def __init__(self, host: str, num_ctx: int = 4096) -> None:
        self.host = host
        self.num_ctx = num_ctx

    def status(self) -> OllamaStatus:
        try:
            # A local server accepts at once. The short connect limit matters on Windows,
            # where a closed port takes seconds to refuse and would stall every page.
            timeout = httpx.Timeout(3.0, connect=0.5)
            response = httpx.get(f"{self.host}/api/tags", timeout=timeout, trust_env=False)
            response.raise_for_status()
            models = sorted(m["name"] for m in response.json().get("models", []))
        except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError):
            return OllamaStatus(connected=False)
        return OllamaStatus(connected=True, models=models)

    def ensure_ready(self, model: str) -> None:
        status = self.status()
        if not status.connected:
            raise OllamaError(
                f"Cannot reach Ollama at {self.host}. Start the Ollama app (or run `ollama serve`) and try again."
            )
        if not status.has_model(model):
            raise OllamaError(f"The model '{model}' is not installed. Run: `ollama pull {model}`")

    def chat_model(self, model: str, temperature: float) -> ChatOllama:
        return ChatOllama(
            model=model,
            base_url=self.host,
            temperature=temperature,
            num_ctx=self.num_ctx,
            num_predict=700,
            client_kwargs={"timeout": 300.0, "trust_env": False},
        )
