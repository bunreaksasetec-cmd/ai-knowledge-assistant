"""Small HTML building blocks. All dynamic text is escaped."""

from __future__ import annotations

from datetime import datetime
from html import escape

import streamlit as st

from src.library import DocumentRecord, IngestResult


def page_header(title: str, subtitle: str, eyebrow: str = "AI Knowledge Assistant") -> None:
    st.markdown(
        f'<div class="page-header"><div class="eyebrow">{escape(eyebrow)}</div>'
        f"<h1>{escape(title)}</h1><p>{escape(subtitle)}</p></div>",
        unsafe_allow_html=True,
    )


def stat_cards(items: list[tuple[str, str, str]]) -> None:
    """``items`` is a list of (label, value, hint)."""
    cards = "".join(
        f'<div class="stat-card"><div class="stat-label">{escape(label)}</div>'
        f'<div class="stat-value">{escape(value)}</div><div class="stat-hint">{escape(hint)}</div></div>'
        for label, value, hint in items
    )
    st.markdown(f'<div class="stat-grid">{cards}</div>', unsafe_allow_html=True)


def format_size(size: int) -> str:
    return f"{size / 1024 / 1024:.1f} MB" if size >= 1024 * 1024 else f"{max(1, size // 1024)} KB"


def format_date(iso: str) -> str:
    try:
        return datetime.fromisoformat(iso).astimezone().strftime("%d %b %Y, %H:%M")
    except ValueError:
        return iso


def document_card(record: DocumentRecord) -> str:
    badge = '<span class="badge badge-ok">Active</span>' if record.active else '<span class="badge">Inactive</span>'
    return (
        f'<div class="doc-card"><div class="doc-icon">{escape(record.extension[1:].upper())}</div>'
        f'<div class="doc-main"><div class="doc-name">{escape(record.name)}</div>'
        f'<div class="doc-meta">{record.pages} page(s) · {record.chunks} chunk(s) · '
        f"{format_size(record.size_bytes)} · {escape(format_date(record.uploaded_at))}</div></div>{badge}</div>"
    )


def show_ingest_results(results: list[IngestResult]) -> None:
    for result in results:
        show = {"indexed": st.success, "duplicate": st.info, "failed": st.error}[result.status]
        label = {"indexed": "Indexed", "duplicate": "Skipped duplicate", "failed": "Failed"}[result.status]
        # Backticks render the filename literally (no Markdown from the user's file name).
        show(f"**{label}:** `{result.name}` — {result.message}")
