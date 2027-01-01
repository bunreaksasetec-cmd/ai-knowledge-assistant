"""Multi-file upload with per-document processing status."""

from __future__ import annotations

import streamlit as st

from components.cards import show_ingest_results
from components.services import current_settings, get_services


def upload_panel(key: str) -> None:
    services = get_services()
    version_key, results_key = f"{key}_version", f"{key}_results"
    version = st.session_state.setdefault(version_key, 0)
    files = st.file_uploader(
        f"PDF or TXT, up to {services.config.max_file_mb} MB each",
        type=["pdf", "txt"],
        accept_multiple_files=True,
        key=f"{key}_files_{version}",
    )
    if st.button("Process documents", type="primary", disabled=not files, key=f"{key}_go", width="stretch"):
        settings = current_settings()
        results = []
        with st.status("Processing documents...", expanded=True) as status:
            for file in files:
                st.text(f"Reading and indexing {file.name}")
                results.append(services.library.add(file.name, file.getvalue(), settings))
            status.update(label="Processing finished", state="complete", expanded=False)
        st.session_state[results_key] = results
        st.session_state[version_key] += 1  # a new key empties the uploader
        st.rerun()
    show_ingest_results(st.session_state.pop(results_key, []))
