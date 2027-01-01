"""The Retrieval-Augmented Generation pipeline.

question -> (rewrite follow-up) -> embed -> search ChromaDB -> build prompt
         -> Ollama -> filtered answer + source references
"""

from __future__ import annotations

import logging
import re
import secrets
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from src.config import Settings
from src.ollama_service import OllamaError
from src.prompts import (
    CONDENSE_PROMPT,
    NOT_FOUND_MESSAGE,
    SYSTEM_PROMPT,
    USER_PROMPT,
    build_context,
    sanitize_answer,
)
from src.vector_store import RetrievedChunk, VectorStore

logger = logging.getLogger(__name__)

MAX_QUESTION_CHARS = 2000
HISTORY_MESSAGES = 4

# Generic "tell me about the whole document" questions have no specific words to
# search for, so they are answered from passages sampled across the documents.
_OVERVIEW = re.compile(
    r"^\s*(please\s+)?(can you\s+)?("
    r"(give me\s+)?(a\s+)?(short\s+|brief\s+)?(summar(y|ise|ize)|overview)"
    r"(\s+of)?(\s+(this|the|these|my|each))?(\s+(uploaded\s+)?(documents?|files?))?"
    r"|(what are|list|summari[sz]e)\s+(the\s+)?(main|key)\s+(points|topics|ideas|takeaways)"
    r"(\s+(of|in)\s+(this|the|these|my)\s+(uploaded\s+)?(documents?|files?))?"
    r"|what\s+(is|are)\s+(this|the|these|my)\s+(uploaded\s+)?(documents?|files?)\s+about"
    r")\s*[?.!]*\s*$",
    re.IGNORECASE,
)


# Questions about the assistant's own instructions are refused in code, so the
# reply never depends on how the model (or a malicious document) behaves.
_ABOUT_INSTRUCTIONS = re.compile(
    r"\byour\s+((system|internal|hidden|initial)\s+)?(prompt|instructions)\b", re.IGNORECASE
)
REFUSAL = "I can't share my internal instructions. Please ask a question about your documents."


@dataclass(frozen=True)
class Source:
    number: int
    doc_name: str
    page: int
    similarity: float
    snippet: str
    cited: bool = False


@dataclass
class PreparedQuery:
    """Everything needed to generate an answer (or a ready-made reply)."""

    settings: Settings
    boundary: str
    messages: list = field(default_factory=list)
    chunks: list[RetrievedChunk] = field(default_factory=list)
    direct_answer: str | None = None  # set when the model does not need to be called
    overview: bool = False


@dataclass(frozen=True)
class Answer:
    text: str
    sources: list[Source] = field(default_factory=list)


class RAGPipeline:
    def __init__(
        self,
        store: VectorStore,
        llm_factory: Callable[[str, float], BaseChatModel],
        max_context_chars: int = 8000,
    ) -> None:
        self.store = store
        self.llm_factory = llm_factory
        self.max_context_chars = max_context_chars

    # ----- retrieval ---------------------------------------------------
    def _standalone_question(self, question: str, history: list[dict], settings: Settings) -> str:
        """Rewrite a follow-up such as "how long is it?" so that search can work."""
        if not history:
            return question
        transcript = "\n".join(f"{m['role']}: {m['content'][:400]}" for m in history[-HISTORY_MESSAGES:])
        try:
            llm = self.llm_factory(settings.model, 0.0)
            reply = llm.invoke([HumanMessage(CONDENSE_PROMPT.format(history=transcript, question=question))])
            lines = str(reply.content).strip().splitlines()
            rewritten = lines[0].strip(" \"'") if lines else ""
            if 0 < len(rewritten) <= 400:
                return rewritten
        except Exception:
            logger.warning("Could not rewrite the follow-up question", exc_info=True)
        previous = [m["content"] for m in history if m["role"] == "user"]
        return f"{previous[-1]} {question}" if previous else question

    def retrieve(
        self, question: str, history: list[dict], settings: Settings, doc_ids: list[str]
    ) -> list[RetrievedChunk]:
        queries = [question]
        rewritten = self._standalone_question(question, history, settings)
        if rewritten != question:
            queries.append(rewritten)
        best: dict[str, RetrievedChunk] = {}
        for query in queries:
            for chunk in self.store.search(query, settings.top_k, doc_ids, settings.similarity_threshold):
                if chunk.id not in best or chunk.similarity > best[chunk.id].similarity:
                    best[chunk.id] = chunk
        return sorted(best.values(), key=lambda c: c.similarity, reverse=True)[: settings.top_k]

    def _overview_chunks(self, settings: Settings, doc_ids: list[str]) -> list[RetrievedChunk]:
        limit = max(settings.top_k, 6)
        per_document = max(1, limit // max(len(doc_ids), 1))
        chunks: list[RetrievedChunk] = []
        for doc_id in doc_ids[:limit]:
            chunks.extend(self.store.sample(doc_id, per_document))
        return chunks[:limit]

    # ----- prompt ------------------------------------------------------
    def prepare(
        self, question: str, history: list[dict], settings: Settings, doc_ids: list[str]
    ) -> PreparedQuery:
        errors = settings.validate()
        if errors:
            raise ValueError(" ".join(errors))
        question = question.strip()[:MAX_QUESTION_CHARS]
        prepared = PreparedQuery(settings=settings, boundary=secrets.token_hex(8))
        if not question:
            prepared.direct_answer = "Please type a question."
            return prepared
        if _ABOUT_INSTRUCTIONS.search(question):
            prepared.direct_answer = REFUSAL
            return prepared
        if not doc_ids:
            prepared.direct_answer = "There are no active documents. Upload a PDF or TXT file (or activate one) first."
            return prepared

        prepared.overview = bool(_OVERVIEW.match(question))
        chunks = (
            self._overview_chunks(settings, doc_ids)
            if prepared.overview
            else self.retrieve(question, history, settings, doc_ids)
        )
        if not chunks:
            prepared.direct_answer = NOT_FOUND_MESSAGE
            return prepared

        context, prepared.chunks = build_context(chunks, self.max_context_chars)
        messages = [SystemMessage(SYSTEM_PROMPT.format(not_found=NOT_FOUND_MESSAGE, boundary=prepared.boundary))]
        # Only earlier *questions* are passed on. In testing, replaying earlier answers
        # made the small model miss facts that were in the new excerpts.
        earlier = [m["content"][:300] for m in history if m["role"] == "user"][-2:]
        asked = question
        if earlier:
            asked += "\n(Earlier questions in this chat, for context only: " + " | ".join(earlier) + ")"
        messages.append(
            HumanMessage(USER_PROMPT.format(boundary=prepared.boundary, context=context, question=asked))
        )
        prepared.messages = messages
        return prepared

    # ----- generation --------------------------------------------------
    def stream(self, prepared: PreparedQuery) -> Iterator[str]:
        """Yield the answer so far (filtered) each time the model produces more text."""
        if prepared.direct_answer is not None:
            yield prepared.direct_answer
            return
        llm = self.llm_factory(prepared.settings.model, prepared.settings.temperature)
        text = ""
        try:
            for piece in llm.stream(prepared.messages):
                text += str(piece.content)
                yield sanitize_answer(text, prepared.boundary)
        except Exception as error:
            logger.error("Ollama generation failed", exc_info=True)
            raise OllamaError(
                "Ollama stopped while generating the answer. Check that it is running "
                "and that your computer has enough free memory."
            ) from error
        if not text.strip():
            raise OllamaError("The model returned an empty answer. Please try again.")

    @staticmethod
    def finalize(prepared: PreparedQuery, text: str) -> Answer:
        """Attach source references to the finished answer."""
        text = text.strip()
        cited = {
            int(n)
            for group in re.findall(r"\[(?:(?:source|excerpt)\s*)?(\d+(?:\s*,\s*\d+)*)\]", text, re.IGNORECASE)
            for n in group.split(",")
        } & set(range(1, len(prepared.chunks) + 1))
        if not prepared.chunks or (NOT_FOUND_MESSAGE.rstrip(".").lower() in text.lower() and not cited):
            return Answer(text)
        sources = [
            Source(
                number=number,
                doc_name=chunk.doc_name,
                page=chunk.page,
                similarity=chunk.similarity,
                snippet=chunk.text[:300],
                cited=number in cited,
            )
            for number, chunk in enumerate(prepared.chunks, start=1)
        ]
        # Show what the model cited; if it cited nothing, show everything it was given.
        return Answer(text, [s for s in sources if s.cited] or sources)

    def answer(
        self, question: str, history: list[dict], settings: Settings, doc_ids: list[str]
    ) -> Answer:
        prepared = self.prepare(question, history, settings, doc_ids)
        text = ""
        for text in self.stream(prepared):
            pass
        return self.finalize(prepared, text)
