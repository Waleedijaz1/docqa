"""Streamlit front-end for the DocQA API.

Run:  streamlit run ui/streamlit_app.py   (with the API running on DOCQA_API_URL)
"""

from __future__ import annotations

import html
import os
import re

import requests
import streamlit as st

API_URL = os.environ.get("DOCQA_API_URL", "http://localhost:8000").rstrip("/")

# Short button label -> full question.
EXAMPLES = {
    "Paternity leave": "How many days of paternity leave do I get, and by when must I take it?",
    "Working from Dubai": "Can I work from Dubai for a month?",
    "OPD insurance limit": "What is the OPD limit on medical insurance?",
    "Provident fund vesting": "When does the company's provident fund contribution vest?",
    "G5 notice period": "What is the notice period for a G5 employee?",
    "Promotion eligibility": "Am I eligible for promotion after 14 months if I was rated 4 twice?",
}

st.set_page_config(page_title="DocQA - HR Policy Assistant", page_icon="📄", layout="wide")


# ------------------------------------------------------------------ helpers
@st.cache_data(ttl=30)
def api_health() -> dict | None:
    try:
        return requests.get(f"{API_URL}/health", timeout=5).json()
    except (requests.RequestException, ValueError):
        return None


@st.cache_data(ttl=3600, show_spinner=False)
def page_png(doc_id: str, page: int) -> bytes | None:
    try:
        r = requests.get(f"{API_URL}/documents/{doc_id}/pages/{page}.png", timeout=30)
    except requests.RequestException:
        return None
    return r.content if r.ok else None


def error_text(r: requests.Response) -> str:
    try:
        detail = r.json().get("detail", r.text)
        if isinstance(detail, list):  # FastAPI validation errors
            return "; ".join(str(d.get("msg", d)) for d in detail)
        return str(detail)
    except (ValueError, AttributeError):
        return r.text or f"HTTP {r.status_code}"


def md_safe(text: str) -> str:
    """Stop Streamlit from reading '$' as LaTeX in answers."""
    return text.replace("$", "\\$")


def find_span(passage: str, quote: str) -> tuple[int, int] | None:
    tokens = quote.split()
    if not tokens:
        return None
    m = re.search(r"\s+".join(map(re.escape, tokens)), passage, flags=re.IGNORECASE)
    return m.span() if m else None


def highlight(passage: str, quotes: list[str]) -> str:
    """HTML for the passage with every cited quote highlighted. All text is escaped."""
    spans = sorted({s for q in quotes if (s := find_span(passage, q))})
    out, cursor = [], 0
    for start, end in spans:
        if start < cursor:  # overlapping quotes
            continue
        out.append(html.escape(passage[cursor:start]))
        out.append(f"<mark>{html.escape(passage[start:end])}</mark>")
        cursor = end
    out.append(html.escape(passage[cursor:]))
    return "".join(out).replace("\n", "<br>")


def relevance(contexts: list[dict]) -> list[float]:
    """Scores scaled to 0.1-1.0 within this result list (raw scores differ by retrieval mode)."""
    scores = [c["score"] for c in contexts]
    lo, hi = min(scores, default=0), max(scores, default=0)
    return [1.0 if hi == lo else 0.1 + 0.9 * (s - lo) / (hi - lo) for s in scores]


def group_citations(citations: list[dict]) -> list[dict]:
    """One entry per source passage, even when several quotes come from it."""
    groups: dict[str, dict] = {}
    for c in citations:
        g = groups.setdefault(c["chunk_id"], {**c, "numbers": [], "quotes": [], "pages": [], "verified": True})
        if c["number"] not in g["numbers"]:
            g["numbers"].append(c["number"])
        g["quotes"].append(c["quote"])
        g["pages"] = sorted(set(g["pages"]) | set(c["pages"]))
        g["verified"] = g["verified"] and c["verified"]
    return list(groups.values())


# ---------------------------------------------------------------- rendering
def render_passages(contexts: list[dict], key: str) -> None:
    for c, rel in zip(contexts, relevance(contexts)):
        pages = ", ".join(map(str, c["pages"]))
        with st.expander(f"#{c['rank']} · {c['title']} › {c['section']} · p. {pages}"):
            st.progress(rel, text=f"Relevance (relative to the other results) · raw score {c['score']:.3f}")
            st.write(c["text"])


def render_answer(data: dict, key: str) -> None:
    if data["abstained"]:
        st.warning(md_safe(data["answer"]))
    else:
        st.markdown(md_safe(data["answer"]))

    groups = group_citations(data["citations"])
    if groups:
        st.markdown("**Sources**")
        for i, g in enumerate(groups):
            marks = "".join(f"[{n}]" for n in g["numbers"])
            pages = ", ".join(map(str, g["pages"]))
            badge = "✅ verbatim" if g["verified"] else "⚠️ quote not found verbatim"
            with st.expander(f"{marks} {g['title']} › {g['section']} · page {pages} · {badge}"):
                st.markdown(
                    f"<div style='font-size:0.92em;line-height:1.55'>{highlight(g['passage'], g['quotes'])}</div>",
                    unsafe_allow_html=True,
                )
                st.caption(g["source"])
                if g["pages"]:
                    page = g["pages"][0]
                    if st.toggle(f"Show original page {page}", key=f"{key}-page-{i}"):
                        png = page_png(g["doc_id"], page)
                        if png:
                            st.image(png, caption=f"{g['source']}, page {page}", width="stretch")
                        else:
                            st.error("Could not load this page from the API.")

    lat = data["latency_ms"]
    st.caption(f"{data['model']} · retrieval {lat['retrieval']:.0f} ms · answer {lat['generation']:.0f} ms")
    if st.session_state.get("show_contexts"):
        with st.expander("All retrieved passages"):
            render_passages(data["contexts"], key)


def render_message(msg: dict, idx: int) -> None:
    with st.chat_message(msg["role"]):
        if msg["role"] == "user":
            st.markdown(md_safe(msg["content"]))
        elif msg.get("error"):
            st.error(msg["error"])
        elif msg.get("kind") == "retrieval":
            st.markdown("Top passages (retrieval only, no answer generated):")
            render_passages(msg["data"], f"m{idx}")
        else:
            render_answer(msg["data"], f"m{idx}")


def ask(question: str, mode: str, top_k: int, retrieval_only: bool) -> dict:
    payload = {"question": question, "mode": mode, "top_k": top_k}
    endpoint = "retrieve" if retrieval_only else "query"
    try:
        r = requests.post(f"{API_URL}/{endpoint}", json=payload, timeout=300)
    except requests.RequestException:
        return {"role": "assistant", "error": f"Could not reach the API at {API_URL}."}
    if not r.ok:
        return {"role": "assistant", "error": error_text(r)}
    return {"role": "assistant", "kind": "retrieval" if retrieval_only else "answer", "data": r.json()}


# ------------------------------------------------------------------ sidebar
health = api_health()
with st.sidebar:
    st.header("📄 DocQA")
    if health:
        st.success(f"Online · {health['documents']} documents")
        if health.get("generation", "").startswith("extractive"):
            st.info("No Claude API key on the server, so answers are quoted word-for-word from the documents.")
    else:
        st.error("The DocQA API is not reachable. Start it with `scripts\\start.ps1` or `uvicorn api.main:app`.")

    if st.button("New chat", width="stretch", disabled=not st.session_state.get("messages")):
        st.session_state["messages"] = []
        st.rerun()

    with st.expander("Advanced settings"):
        mode = st.selectbox(
            "Retrieval mode",
            ["hybrid_rerank", "hybrid", "dense_rerank", "dense", "bm25"],
            help="hybrid = keyword (BM25) + embedding search combined; _rerank re-scores with a cross-encoder.",
        )
        top_k = st.slider("Passages used for the answer", 1, 10, 5)
        retrieval_only = st.toggle("Retrieval only (no answer)", value=False)
        st.toggle("Show all retrieved passages", value=False, key="show_contexts")

    with st.expander("Add a document (admin)"):
        if health and not health.get("uploads_enabled", False):
            st.caption("Uploads are turned off on this server (no DOCQA_ADMIN_API_KEY set).")
        else:
            admin_key = st.text_input("Admin key", type="password", help="The DOCQA_ADMIN_API_KEY value from the server's .env")
            upload = st.file_uploader("PDF file", type=["pdf"])
            if st.button("Upload and index", disabled=not (upload and admin_key)):
                with st.spinner("Checking, parsing and indexing..."):
                    try:
                        r = requests.post(
                            f"{API_URL}/ingest",
                            files={"file": (upload.name, upload.getvalue(), "application/pdf")},
                            headers={"X-API-Key": admin_key},
                            timeout=600,
                        )
                        if r.ok:
                            st.success(f"Added {r.json()['added']} ({r.json()['pages']} pages).")
                            api_health.clear()
                        else:
                            st.error(error_text(r))
                    except requests.RequestException:
                        st.error("Could not reach the API.")

# --------------------------------------------------------------------- main
messages: list[dict] = st.session_state.setdefault("messages", [])

if not messages:
    st.title("HR Policy Assistant")
    st.caption(
        "Ask about the Kestrel Grid Solutions employee handbook. "
        "Every answer links to the exact passage it came from."
    )
    st.markdown("**Try one of these:**")
    cols = st.columns(3)
    for i, (label, q) in enumerate(EXAMPLES.items()):
        if cols[i % 3].button(label, help=q, width="stretch"):
            st.session_state["pending"] = q
            st.rerun()

for i, msg in enumerate(messages):
    render_message(msg, i)

question = st.chat_input("Ask a question about the HR policies", disabled=health is None)
question = question or st.session_state.pop("pending", None)
if question:
    question = question.strip()[:1000]
    messages.append({"role": "user", "content": question})
    render_message(messages[-1], len(messages) - 1)
    with st.chat_message("assistant"):
        with st.spinner("Searching the policies..."):
            reply = ask(question, mode, top_k, retrieval_only)
    messages.append(reply)
    st.rerun()
