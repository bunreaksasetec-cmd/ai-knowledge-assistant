import streamlit as st

from components.cards import document_card, page_header
from components.services import get_services
from components.uploader import upload_panel

services = get_services()
library = services.library
page_header("Documents", "Upload, activate and remove the files in your knowledge base.")

with st.container(border=True):
    upload_panel("documents")

documents = library.documents()
st.subheader(f"Library ({len(documents)})")
if not documents:
    st.markdown('<div class="empty-state">Your library is empty.</div>', unsafe_allow_html=True)

for document in documents:
    info, toggle, remove = st.columns([5, 1.1, 1.9], vertical_alignment="center")
    info.markdown(document_card(document), unsafe_allow_html=True)
    active = toggle.toggle("Use", value=document.active, key=f"active_{document.doc_id}")
    if active != document.active:
        library.set_active(document.doc_id, active)
        st.rerun()
    with remove.popover("Remove", width="stretch"):
        st.write("Delete this document and its index? Your original file elsewhere is not touched.")
        if st.button("Yes, remove", key=f"remove_{document.doc_id}", type="primary"):
            library.remove(document.doc_id)
            st.rerun()
