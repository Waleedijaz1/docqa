"""Streamlit front-end for the DocQA API.

Run:  streamlit run ui/streamlit_app.py   (with the API running on DOCQA_API_URL)
"""

from __future__ import annotations

import html
import os

import requests
import streamlit as st

API_URL = os.environ.get("DOCQA_API_URL", "http://localhost:8000").rstrip("/")

EXAMPLES = [
    "How many days of paternity leave do I get, and by when must I take it?",
    "Can I work from Dubai for a month?",
    "What is the OPD limit on medical insurance?",
    "When does the company's provident fund contribution vest?",
    "What is the notice period for a G5 employee?",
    "Am I eligible for promotion after 14 months if I was rated 4 twice?",
]

st.set_page_config(page_title="DocQA - HR Policy Assistant", page_icon="📄", layout="wide")


@st.cache_data(ttl=30)
def api_health() -> dict | None:
    try:
        return requests.get(f"{API_URL}/health", timeout=5).json()
    except requests.RequestException:
        return None


def highlight(passage: str, quote: str) -> str:
    """Return HTML for the passage with the cited quote highlighted."""
    safe = html.escape(passage)
    q = html.escape(quote)
    if q and q in safe:
        safe = safe.replace(q, f"<mark>{q}</mark>", 1)
    return safe.replace("\n\n", "<br><br>")


# ------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Settings")
    health = api_health()
    if health:
        st.success(f"API online · {health['documents']} docs · {health['chunks']} chunks ({health['strategy']})")
        if health.get("generation", "").startswith("extractive"):
            st.info("No ANTHROPIC_API_KEY set: answers are extracted verbatim from the documents. Add a key to .env for Claude-written answers.")
    else:
        st.error(f"API not reachable at {API_URL}. Start it with `uvicorn api.main:app`.")
    mode = st.selectbox(
        "Retrieval mode",
        ["hybrid_rerank", "hybrid", "dense_rerank", "dense", "bm25"],
        help="hybrid = BM25 + embeddings fused with RRF; _rerank adds a cross-encoder.",
    )
    top_k = st.slider("Passages sent to the LLM", 1, 10, 5)
    retrieval_only = st.toggle("Retrieval only (no LLM call)", value=False)
    show_contexts = st.toggle("Show retrieved passages", value=False)
    st.divider()
    st.caption("Upload another PDF to add it to the corpus")
    upload = st.file_uploader("PDF", type=["pdf"], label_visibility="collapsed")
    if upload and st.button("Ingest"):
        with st.spinner("Parsing, chunking and embedding..."):
            r = requests.post(f"{API_URL}/ingest", files={"file": (upload.name, upload.getvalue())}, timeout=600)
        st.write(r.json())
        api_health.clear()

# ------------------------------------------------------------------- main
st.title("📄 DocQA")
st.caption("Ask questions about the Kestrel Grid Solutions employee handbook. Every answer cites the exact passage it came from.")

cols = st.columns(3)
for i, ex in enumerate(EXAMPLES):
    if cols[i % 3].button(ex, use_container_width=True):
        st.session_state["question"] = ex

question = st.text_input("Your question", key="question", placeholder="e.g. How much is the internet allowance?")

if question:
    payload = {"question": question, "mode": mode, "top_k": top_k}
    if retrieval_only:
        with st.spinner("Retrieving..."):
            r = requests.post(f"{API_URL}/retrieve", json=payload, timeout=120)
        if r.ok:
            for c in r.json():
                with st.expander(f"#{c['rank']} · {c['title']} › {c['section']} · p.{','.join(map(str, c['pages']))} · score {c['score']:.3f}"):
                    st.write(c["text"])
        else:
            st.error(r.text)
    else:
        with st.spinner("Thinking..."):
            r = requests.post(f"{API_URL}/query", json=payload, timeout=300)
        if not r.ok:
            st.error(r.json().get("detail", r.text))
        else:
            data = r.json()
            (st.warning if data["abstained"] else st.markdown)(data["answer"])
            if data["citations"]:
                st.subheader("Sources")
                for c in data["citations"]:
                    pages = ", ".join(map(str, c["pages"]))
                    badge = "✅ verbatim" if c["verified"] else "⚠️ quote not found verbatim"
                    with st.expander(f"[{c['number']}] {c['title']} › {c['section']} · page {pages} · {badge}"):
                        st.markdown(f"> {c['quote']}")
                        st.markdown(
                            f"<div style='font-size:0.9em;opacity:0.85'>{highlight(c['passage'], c['quote'])}</div>",
                            unsafe_allow_html=True,
                        )
                        st.caption(f"{c['source']} · chars {c['quote_start']}-{c['quote_end']}")
            lat = data["latency_ms"]
            st.caption(f"Model: {data['model']} · retrieval {lat['retrieval']:.0f} ms · generation {lat['generation']:.0f} ms")
            if show_contexts:
                st.subheader("Retrieved passages")
                for c in data["contexts"]:
                    with st.expander(f"#{c['rank']} · {c['title']} › {c['section']} · score {c['score']:.3f}"):
                        st.write(c["text"])
