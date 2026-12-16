"""
streamlit_app.py - The user interface.

It does NOT contain any AI logic. It only sends requests to the FastAPI
backend and displays the results. (Frontend and backend are separate,
like in real products.)

Run (in a second terminal, while the API is running):
    streamlit run frontend/streamlit_app.py
"""
import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="AI Research Assistant", page_icon="📚", layout="wide")


def api(method: str, path: str, **kwargs):
    """Small helper that calls the backend and shows errors nicely."""
    try:
        r = requests.request(method, f"{API_URL}{path}", timeout=120, **kwargs)
    except requests.ConnectionError:
        st.error(f"Can't reach the API at {API_URL}. Is `uvicorn app.api:app` running?")
        st.stop()
    if not r.ok:
        detail = r.json().get("detail", r.text) if r.headers.get("content-type", "").startswith("application/json") else r.text
        st.error(f"Error {r.status_code}: {detail}")
        return None
    return r.json()


# ---------------------------------------------------------------- Sidebar
with st.sidebar:
    st.header("📄 Documents")

    uploaded = st.file_uploader("Upload PDF, TXT or MD", type=["pdf", "txt", "md"])
    if uploaded and st.button("Add to knowledge base", use_container_width=True):
        with st.spinner("Reading, chunking and embedding..."):
            res = api("POST", "/documents", files={"file": (uploaded.name, uploaded.getvalue())})
        if res:
            st.success(f"Added {res['document']}: {res['pages']} pages → {res['chunks']} chunks")

    docs = api("GET", "/documents") or []
    st.subheader("In knowledge base")
    if not docs:
        st.caption("No documents yet.")
    selected = []
    for d in docs:
        col1, col2 = st.columns([4, 1])
        if col1.checkbox(f"{d['name']} ({d['chunks']} chunks)", value=True, key=f"sel_{d['name']}"):
            selected.append(d["name"])
        if col2.button("🗑", key=f"del_{d['name']}", help="Delete"):
            api("DELETE", f"/documents/{d['name']}")
            st.rerun()

    st.divider()
    top_k = st.slider("Chunks to retrieve (top-k)", 1, 10, 4)
    if st.button("Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# ---------------------------------------------------------------- Chat
st.title("📚 AI Research Assistant")
st.caption("Ask questions about your documents. Answers cite their sources.")

if "messages" not in st.session_state:
    st.session_state.messages = []


def show_sources(sources):
    if not sources:
        return
    with st.expander(f"Sources ({len(sources)})"):
        for s in sources:
            st.markdown(f"**[{s['number']}] {s['document']} — page {s['page']}** · similarity {s['similarity']:.2f}")
            st.caption(s["excerpt"])


for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        show_sources(msg.get("sources"))

if question := st.chat_input("Ask a question about your documents..."):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        if not docs:
            st.warning("Upload a document first.")
        elif not selected:
            st.warning("Select at least one document in the sidebar.")
        else:
            with st.spinner("Searching documents and writing answer..."):
                res = api("POST", "/ask", json={"question": question, "top_k": top_k, "documents": selected})
            if res:
                st.markdown(res["answer"])
                show_sources(res["sources"])
                st.session_state.messages.append(
                    {"role": "assistant", "content": res["answer"], "sources": res["sources"]}
                )
