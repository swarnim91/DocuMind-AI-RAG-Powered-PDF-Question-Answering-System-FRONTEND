import base64
import os
from pathlib import Path
import re

from dotenv import load_dotenv
import requests
import streamlit as st

load_dotenv()
_raw_backend_url = os.getenv("BACKEND_URL", "https://coder-swarnim-documind.hf.space").strip().rstrip("/")
if _raw_backend_url.endswith("/api/inngest"):
    _raw_backend_url = _raw_backend_url[: -len("/api/inngest")]
_hf_match = re.match(r"^https?://huggingface\.co/spaces/([^/]+)/([^/]+)$", _raw_backend_url)
if _hf_match:
    _owner, _space = _hf_match.groups()
    _raw_backend_url = f"https://{_owner.lower()}-{_space.lower()}.hf.space"
BACKEND_URL = _raw_backend_url

st.set_page_config(page_title="RAG Ingest PDF", page_icon="📄", layout="centered")


def ingest_pdf(file) -> dict:
    safe_name = Path(file.name).name
    payload = {
        "filename": safe_name,
        "content_base64": base64.b64encode(file.getvalue()).decode("ascii"),
    }
    resp = requests.post(f"{BACKEND_URL}/ingest", json=payload, timeout=120)
    resp.raise_for_status()
    return resp.json()


def query_pdf(question: str, top_k: int) -> dict:
    payload = {"question": question, "top_k": top_k}
    resp = requests.post(f"{BACKEND_URL}/query", json=payload, timeout=120)
    resp.raise_for_status()
    return resp.json()


st.title("Upload a PDF to Ingest")
uploaded = st.file_uploader("Choose a PDF", type=["pdf"], accept_multiple_files=False)

if uploaded is not None:
    file_key = f"{uploaded.name}:{uploaded.size}"
    safe_name = Path(uploaded.name).name
    if st.session_state.get("last_ingested_file") != file_key:
        try:
            with st.spinner("Uploading and ingesting PDF..."):
                result = ingest_pdf(uploaded)
                st.session_state["last_ingested_file"] = file_key
            ingested = result.get("ingested", 0)
            st.success(f"Ingested {ingested} chunks from: {safe_name}")
            st.caption("You can upload another PDF if you like.")
        except Exception as exc:
            st.error(f"Failed to ingest PDF: {exc}")
    else:
        st.info(f"Ready: {safe_name} already ingested.")

st.divider()
st.title("Ask a question about your PDFs")

with st.form("rag_query_form"):
    question = st.text_input("Your question")
    top_k = st.number_input("How many chunks to retrieve", min_value=1, max_value=20, value=5, step=1)
    submitted = st.form_submit_button("Ask")

    if submitted and question.strip():
        try:
            with st.spinner("Searching documents and generating answer..."):
                output = query_pdf(question.strip(), int(top_k))
                answer = output.get("answer", "")
                sources = output.get("sources", [])

            st.subheader("Answer")
            st.write(answer or "(No answer)")
            if sources:
                st.caption("Sources")
                for s in sources:
                    st.write(f"- {s}")
        except Exception as exc:
            st.error(f"Failed to generate answer: {exc}")
