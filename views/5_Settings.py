import streamlit as st

from components.cards import page_header, show_ingest_results
from components.services import current_settings, get_services, ollama_status
from src.config import LIMITS, Settings, save_settings

services = get_services()
settings = current_settings()
status = ollama_status(services.config.ollama_host)
page_header("Settings", "Tune the model, the retrieval step and how documents are split.")

if flash := st.session_state.pop("settings_flash", None):
    st.success(flash)

# Embedding models cannot chat, so they are not offered.
installed = [m for m in status.models if "embed" not in m]
options = installed if status.has_model(settings.model) else [settings.model, *installed]
selected = next((m for m in options if m in {settings.model, f"{settings.model}:latest"}), options[0])

with st.form("settings"):
    st.markdown("**Language model**")
    model = st.selectbox("Ollama model", options, index=options.index(selected), accept_new_options=True)
    temperature = st.slider(
        "Temperature", *LIMITS["temperature"], value=float(settings.temperature), step=0.05,
        help="Low values give focused, repeatable answers.",
    )
    st.markdown("**Retrieval**")
    top_k = st.slider("Retrieval top-k", *LIMITS["top_k"], value=settings.top_k, help="Passages sent to the model.")
    threshold = st.slider(
        "Similarity threshold", *LIMITS["similarity_threshold"], value=float(settings.similarity_threshold),
        step=0.01, help="Passages scoring lower are ignored. Higher is stricter.",
    )
    st.markdown("**Chunking**")
    first, second = st.columns(2)
    chunk_size = first.number_input("Chunk size (characters)", *LIMITS["chunk_size"], settings.chunk_size, 50)
    overlap = second.number_input("Chunk overlap (characters)", *LIMITS["chunk_overlap"], settings.chunk_overlap, 10)
    submitted = st.form_submit_button("Save settings", type="primary")

if submitted:
    updated = Settings(
        model=(model or "").strip(),
        top_k=int(top_k),
        chunk_size=int(chunk_size),
        chunk_overlap=int(overlap),
        temperature=float(temperature),
        similarity_threshold=float(threshold),
    )
    errors = updated.validate()
    if errors:
        for error in errors:
            st.error(error)
    else:
        save_settings(services.config, updated)
        st.session_state["settings_flash"] = "Settings saved."
        st.rerun()

reset, reindex = st.columns(2)
if reset.button("Restore defaults", width="stretch"):
    save_settings(services.config, Settings(model=services.config.default_model))
    st.session_state["settings_flash"] = "Default settings restored."
    st.rerun()

documents = services.library.documents()
outdated = [
    d for d in documents
    if (d.chunk_size, d.chunk_overlap) != (settings.chunk_size, settings.chunk_overlap)
]
if reindex.button("Re-index all documents", width="stretch", disabled=not documents):
    with st.spinner("Re-indexing..."):
        show_ingest_results(services.library.reindex_all(settings))
elif outdated:
    st.info(f"{len(outdated)} document(s) use older chunk settings. Re-index to apply the new ones.")

st.caption(f"Embedding model: {services.config.embedding_model} (set in .env) · Ollama: {services.config.ollama_host}")
