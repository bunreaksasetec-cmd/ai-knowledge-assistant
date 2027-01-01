"""Sidebar: logo, navigation and system status."""

from __future__ import annotations

from html import escape

import streamlit as st

from components.services import current_settings, get_services, ollama_status

LOGO = """
<div class="brand">
  <div class="brand-mark">
    <svg viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="currentColor" stroke-width="1.8"
         stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
      <path d="M6 3h8l4 4v14H6z"/><path d="M14 3v4h4"/><circle cx="12" cy="14" r="2.5"/>
      <path d="M12 9.5v2M12 16.5v2M7.5 14h2M14.5 14h2"/>
    </svg>
  </div>
  <div><div class="brand-name">AI Knowledge Assistant</div>
  <div class="brand-tag">Intelligent Document Understanding Powered by RAG.</div></div>
</div>
"""


def _status_row(label: str, ok: bool, detail: str) -> str:
    dot = "dot-ok" if ok else "dot-bad"
    return (
        f'<div class="status-row"><span class="dot {dot}"></span>'
        f'<span>{escape(label)}</span><span class="status-detail">{escape(detail)}</span></div>'
    )


def system_status_rows() -> list[tuple[str, bool, str]]:
    services = get_services()
    status = ollama_status(services.config.ollama_host)
    model = current_settings().model
    return [
        ("Ollama", status.connected, "Connected" if status.connected else "Offline"),
        ("LLM", status.has_model(model), model if status.has_model(model) else "Not available"),
        ("Vector DB", True, f"{services.library.total_chunks()} chunks"),
    ]


def render_sidebar(pages: dict) -> None:
    with st.sidebar:
        st.markdown(LOGO, unsafe_allow_html=True)
        for page, icon in pages.items():
            st.page_link(page, icon=icon)
        rows = "".join(_status_row(*row) for row in system_status_rows())
        st.markdown(
            f'<div class="status-box"><div class="status-title">System status</div>{rows}</div>',
            unsafe_allow_html=True,
        )
