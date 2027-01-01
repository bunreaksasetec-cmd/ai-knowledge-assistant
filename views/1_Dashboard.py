import streamlit as st

from components.cards import document_card, stat_cards
from components.services import current_settings, get_services, ollama_status

services = get_services()
library = services.library
documents = library.documents()
status = ollama_status(services.config.ollama_host)
model = current_settings().model
ready = status.has_model(model)

st.markdown(
    '<div class="hero"><div class="eyebrow">Private · Local · Source-cited</div>'
    "<h1>Welcome to your Knowledge Assistant</h1>"
    "<p>Upload PDF or TXT documents and ask questions in plain language. Answers are generated on "
    "your own computer from the most relevant passages, with page references you can check.</p></div>",
    unsafe_allow_html=True,
)

with st.container(horizontal=True):
    st.page_link("views/2_AI_Assistant.py", label="Open AI Assistant", icon=":material/smart_toy:", width="content")
    st.page_link("views/3_Documents.py", label="Add documents", icon=":material/upload_file:", width="content")

if not status.connected:
    st.warning("Ollama is not running. Start the Ollama app to get answers. Documents can still be uploaded.")
elif not ready:
    st.warning(f"The model `{model}` is not installed. Run `ollama pull {model}` in a terminal.")

stat_cards(
    [
        ("Documents", str(len(documents)), "Uploaded in total"),
        ("Active", str(len(library.active_ids())), "Used to answer questions"),
        ("Indexed chunks", str(library.total_chunks()), "Searchable passages"),
        ("Questions", str(library.questions_asked), "Asked so far"),
    ]
)

st.subheader("Recent documents")
if documents:
    st.markdown("".join(document_card(d) for d in documents[:5]), unsafe_allow_html=True)
else:
    st.markdown(
        '<div class="empty-state">No documents yet. Add your first PDF or TXT file to get started.</div>',
        unsafe_allow_html=True,
    )
