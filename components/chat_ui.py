"""Chat history, suggested questions, source citations and answer generation."""

from __future__ import annotations

import logging

import streamlit as st

from components.services import current_settings, get_services
from src.embeddings import EmbeddingError
from src.ollama_service import OllamaError
from src.rag_pipeline import Source

logger = logging.getLogger(__name__)

SUGGESTIONS = [
    "Summarize these documents",
    "What are the main topics?",
    "What important dates or deadlines are mentioned?",
    "What requirements or rules are described?",
]


def messages() -> list[dict]:
    return st.session_state.setdefault("messages", [])


def show_sources(sources: list[Source]) -> None:
    if not sources:
        return
    cited = any(s.cited for s in sources)
    title = f"{'Sources' if cited else 'Retrieved passages'} ({len(sources)})"
    with st.expander(title):
        for source in sources:
            match = f" · {source.similarity:.0%} match" if source.similarity > 0 else ""
            st.markdown(f"**[{source.number}]** `{source.doc_name}` · Page {source.page}{match}")
            st.text(source.snippet)  # st.text never interprets document content as Markdown/HTML


def render_history() -> None:
    for message in messages():
        with st.chat_message(message["role"]):
            if message.get("error"):
                st.error(message["content"])
            else:
                st.markdown(message["content"])
                show_sources(message.get("sources", []))


def suggestion_buttons() -> str | None:
    st.markdown('<div class="section-label">Try asking</div>', unsafe_allow_html=True)
    columns = st.columns(2)
    for index, suggestion in enumerate(SUGGESTIONS):
        if columns[index % 2].button(suggestion, key=f"suggestion_{index}", width="stretch"):
            return suggestion
    return None


def answer_question(question: str) -> None:
    """Run the RAG pipeline for one question and stream the reply into the chat."""
    services = get_services()
    history = [m for m in messages() if not m.get("error")]
    messages().append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        placeholder = st.empty()
        try:
            settings = current_settings()
            doc_ids = services.library.active_ids()
            if doc_ids:
                services.ollama.ensure_ready(settings.model)
            with st.spinner("Searching your documents..."):
                prepared = services.pipeline.prepare(question, history, settings, doc_ids)
            text = ""
            with st.spinner("Writing the answer..."):
                for text in services.pipeline.stream(prepared):
                    placeholder.markdown(text + " ▌")
            answer = services.pipeline.finalize(prepared, text)
        except (OllamaError, EmbeddingError) as error:
            placeholder.error(str(error))
            messages().append({"role": "assistant", "content": str(error), "error": True})
            return
        except Exception:
            logger.error("Question answering failed", exc_info=True)
            text = "Something went wrong while answering. Details are in the terminal window."
            placeholder.error(text)
            messages().append({"role": "assistant", "content": text, "error": True})
            return
        placeholder.markdown(answer.text)
        show_sources(answer.sources)

    messages().append({"role": "assistant", "content": answer.text, "sources": answer.sources})
    services.library.record_question()
