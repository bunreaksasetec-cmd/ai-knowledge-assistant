import pandas as pd
import streamlit as st

from components.cards import page_header, stat_cards
from components.services import get_services
from components.sidebar import system_status_rows

library = get_services().library
documents = library.documents()
page_header("Analytics", "Usage of your knowledge base and the health of the system.")

stat_cards(
    [
        ("Total documents", str(len(documents)), "In the library"),
        ("Indexed chunks", str(library.total_chunks()), "Vectors in ChromaDB"),
        ("Questions asked", str(library.questions_asked), "All sessions"),
        ("Active documents", str(len(library.active_ids())), "Searched for answers"),
    ]
)

st.subheader("System connection status")
for label, ok, detail in system_status_rows():
    (st.success if ok else st.error)(f"**{label}:** {detail}")

st.subheader("Chunks per document")
if documents:
    frame = pd.DataFrame(
        {
            "Document": [d.name for d in documents],
            "Chunks": [d.chunks for d in documents],
            "Pages": [d.pages for d in documents],
            "Active": [d.active for d in documents],
        }
    )
    st.bar_chart(frame, x="Document", y="Chunks", color="#3b82f6", horizontal=True)
    st.dataframe(frame, hide_index=True, width="stretch")
else:
    st.markdown('<div class="empty-state">Upload a document to see statistics.</div>', unsafe_allow_html=True)
