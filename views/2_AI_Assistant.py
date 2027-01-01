import streamlit as st

from components.cards import page_header
from components.chat_ui import answer_question, messages, render_history, suggestion_buttons
from components.services import current_settings, get_services
from components.uploader import upload_panel

services = get_services()
page_header("AI Assistant", "Ask questions about your documents. Every answer shows where it came from.")

# A question is answered on the run after it is submitted, so that the input can be
# locked meanwhile. (Sending a second question would otherwise cancel the first.)
question = st.session_state.pop("pending_question", None)
busy = question is not None

chat, side = st.container(key="assistant_layout").columns([2.4, 1], gap="large")

with side:
    with st.container(border=True):
        st.markdown("**Add documents**")
        upload_panel("assistant")
    with st.container(border=True):
        active = [d for d in services.library.documents() if d.active]
        st.markdown(f"**Active documents ({len(active)})**")
        for document in active[:8]:
            st.text(document.name)
        if len(active) > 8:
            st.caption(f"and {len(active) - 8} more")
        st.caption(f"Model: {current_settings().model}")
    if st.button("Clear conversation", width="stretch", disabled=busy or not messages()):
        st.session_state["messages"] = []
        st.rerun()

with chat:
    suggested = None
    if not messages() and not busy:
        with st.container(border=True):
            st.markdown("#### How can I help?")
            st.caption("Upload a document on the right, then type a question or pick a suggestion.")
            suggested = suggestion_buttons()
    conversation = st.container()
    with conversation:
        render_history()

typed = st.chat_input(
    "Answering..." if busy else "Ask a question about your documents", max_chars=2000, disabled=busy
)

if busy:
    with conversation:
        answer_question(question)
    st.rerun()  # unlocks the input and refreshes the sidebar counters
elif typed or suggested:
    st.session_state["pending_question"] = typed or suggested
    st.rerun()
