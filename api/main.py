"""FastAPI service.

Run:  uvicorn api.main:app --reload
Docs: http://localhost:8000/docs
"""

from __future__ import annotations

import asyncio
import re
import secrets
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Literal

import anthropic
import pymupdf
from fastapi import Depends, FastAPI, File, Header, HTTPException, Request, Response, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from docqa.config import get_settings
from docqa.generator import use_llm
from docqa.ingest import build_index
from docqa.llm import LLMError
from docqa.pipeline import RAGPipeline

Mode = Literal["dense", "bm25", "hybrid", "dense_rerank", "hybrid_rerank"]
state: dict = {}
ingest_lock = asyncio.Lock()
SAFE_NAME = re.compile(r"[^A-Za-z0-9._-]+")
WEB_DIR = Path(__file__).resolve().parents[1] / "web"

# Strict policy for the web UI: only our own scripts, styles and images; no framing.
# Swagger (/docs, /redoc) loads assets from a CDN, so it is left out.
SECURITY_HEADERS = {
    "Content-Security-Policy": (
        "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' blob: data:; "
        "connect-src 'self'; object-src 'none'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'"
    ),
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "X-Frame-Options": "DENY",
    "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    state["pipeline"] = RAGPipeline(settings)
    # Load the embedding model and reranker now, so the first user question isn't slow.
    await run_in_threadpool(state["pipeline"].retriever.retrieve, "annual leave", None, 1)
    yield
    state.clear()


app = FastAPI(
    title="DocQA",
    description="Question answering over HR policy PDFs with hybrid retrieval, reranking and cited answers.",
    version="1.1.0",
    lifespan=lifespan,
)


# ------------------------------------------------------------------ security
def check_admin_key(key: str | None) -> None:
    expected = get_settings().admin_api_key
    if not expected:
        raise HTTPException(403, "Uploads are disabled. Set DOCQA_ADMIN_API_KEY on the server to enable them.")
    if not key or not secrets.compare_digest(key.encode(), expected.encode()):
        raise HTTPException(401, "Missing or wrong admin key (X-API-Key header).")


def require_admin(x_api_key: str | None = Header(None, description="Admin key, needed to upload PDFs.")) -> None:
    check_admin_key(x_api_key)


@app.middleware("http")
async def security_headers(request: Request, call_next):
    response = await call_next(request)
    if not request.url.path.startswith(("/docs", "/redoc")):
        for name, value in SECURITY_HEADERS.items():
            response.headers.setdefault(name, value)
        # Browsers revalidate (cheap, via ETag) so a new version of the UI shows up right away.
        response.headers.setdefault("Cache-Control", "no-cache")
    return response


@app.middleware("http")
async def guard_uploads(request: Request, call_next):
    """Reject unauthorised or oversized uploads before the request body is read or spooled to disk."""
    if request.url.path == "/ingest" and request.method == "POST":
        try:
            check_admin_key(request.headers.get("x-api-key"))
        except HTTPException as e:
            return JSONResponse({"detail": e.detail}, status_code=e.status_code)
        length = request.headers.get("content-length")
        if length is None or not length.isdigit():
            return JSONResponse({"detail": "Content-Length header required."}, status_code=411)
        if int(length) > get_settings().max_upload_mb * 1024 * 1024 + 64 * 1024:  # + multipart overhead
            return JSONResponse({"detail": f"File too large (max {get_settings().max_upload_mb} MB)."}, status_code=413)
    return await call_next(request)


_hits: dict[str, deque] = defaultdict(deque)


def rate_limit(request: Request) -> None:
    """Simple in-memory sliding-window limit per client address."""
    limit = get_settings().rate_limit_per_minute
    if limit <= 0:
        return
    now = time.monotonic()
    hits = _hits[request.client.host if request.client else "unknown"]
    while hits and now - hits[0] > 60:
        hits.popleft()
    if len(hits) >= limit:
        raise HTTPException(429, "Too many requests, please wait a minute.", headers={"Retry-After": "60"})
    hits.append(now)


# ------------------------------------------------------------------- models
class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000, examples=["How many days of paternity leave do I get?"])
    mode: Mode | None = None
    top_k: int | None = Field(None, ge=1, le=20)


class ContextOut(BaseModel):
    rank: int
    score: float
    scores: dict[str, float]
    chunk_id: str
    doc_id: str
    title: str
    source: str
    section: str
    pages: list[int]
    text: str


class CitationOut(BaseModel):
    number: int
    chunk_id: str
    doc_id: str
    title: str
    source: str
    section: str
    pages: list[int]
    quote: str
    quote_start: int
    quote_end: int
    passage: str
    verified: bool  # quote was found verbatim in the source passage


class QueryResponse(BaseModel):
    question: str
    answer: str
    abstained: bool
    citations: list[CitationOut]
    contexts: list[ContextOut]
    model: str
    latency_ms: dict[str, float]


def _contexts(scored) -> list[ContextOut]:
    return [
        ContextOut(
            rank=i,
            score=sc.score,
            scores=sc.scores,
            chunk_id=sc.chunk.chunk_id,
            doc_id=sc.chunk.doc_id,
            title=sc.chunk.title,
            source=sc.chunk.source,
            section=sc.chunk.section,
            pages=sc.chunk.pages,
            text=sc.chunk.text,
        )
        for i, sc in enumerate(scored, start=1)
    ]


# ---------------------------------------------------------------- endpoints
@app.get("/health")
def health() -> dict:
    p: RAGPipeline = state["pipeline"]
    return {
        "status": "ok",
        "strategy": p.retriever.strategy,
        "chunks": len(p.retriever.chunks),
        "documents": len(p.docs),
        "default_mode": p.settings.retrieval_mode,
        "llm_model": p.settings.llm_model,
        "generation": "claude" if use_llm(p.settings) else "extractive (no API key)",
        "uploads_enabled": bool(p.settings.admin_api_key),
    }


@app.get("/documents")
def documents() -> list[dict]:
    p: RAGPipeline = state["pipeline"]
    return [
        {"doc_id": d.doc_id, "title": d.title, "source": d.source, "pages": d.blocks[-1].page if d.blocks else 0}
        for d in p.docs.values()
    ]


@app.get(
    "/documents/{doc_id}/pages/{page}.png",
    response_class=Response,
    responses={200: {"content": {"image/png": {}}}},
    dependencies=[Depends(rate_limit)],
)
async def page_image(doc_id: str, page: int) -> Response:
    """Render one page of a source PDF as a PNG, so a citation can be checked against the original."""
    p: RAGPipeline = state["pipeline"]
    doc = p.docs.get(doc_id)
    if doc is None:
        raise HTTPException(404, "Unknown document.")
    path = p.settings.pdf_dir / Path(doc.source).name
    if not path.is_file():
        raise HTTPException(404, "Source PDF not found on the server.")

    def render() -> bytes | None:
        with pymupdf.open(path) as pdf:
            if not 1 <= page <= pdf.page_count:
                return None
            return pdf[page - 1].get_pixmap(dpi=110).tobytes("png")

    png = await run_in_threadpool(render)
    if png is None:
        raise HTTPException(404, "Page out of range.")
    return Response(png, media_type="image/png", headers={"Cache-Control": "max-age=3600"})


@app.post("/retrieve", response_model=list[ContextOut], dependencies=[Depends(rate_limit)])
async def retrieve(req: QueryRequest) -> list[ContextOut]:
    p: RAGPipeline = state["pipeline"]
    scored = await run_in_threadpool(p.retriever.retrieve, req.question, req.mode, req.top_k)
    return _contexts(scored)


@app.post("/query", response_model=QueryResponse, dependencies=[Depends(rate_limit)])
async def query(req: QueryRequest) -> QueryResponse:
    p: RAGPipeline = state["pipeline"]
    try:
        ans = await run_in_threadpool(p.ask, req.question, req.mode, req.top_k)
    except anthropic.AuthenticationError as e:
        raise HTTPException(401, "Anthropic API key missing or invalid (set ANTHROPIC_API_KEY).") from e
    except anthropic.RateLimitError as e:
        raise HTTPException(429, "LLM rate limit reached, please retry shortly.") from e
    except anthropic.APIStatusError as e:
        raise HTTPException(502, f"LLM provider error: {e.status_code}") from e
    except anthropic.APIConnectionError as e:
        raise HTTPException(503, "Could not reach the LLM provider.") from e
    except LLMError as e:
        raise HTTPException(502, str(e)) from e

    return QueryResponse(
        question=ans.question,
        answer=ans.answer,
        abstained=ans.abstained,
        citations=[CitationOut(**asdict(c), verified=c.quote_start >= 0) for c in ans.citations],
        contexts=_contexts(ans.contexts),
        model=ans.model,
        latency_ms=ans.latency_ms,
    )


def validate_pdf(data: bytes, max_pages: int) -> int:
    """Check the bytes are a real, readable, text-bearing PDF. Returns the page count."""
    if not data.startswith(b"%PDF-"):
        raise HTTPException(400, "This file is not a PDF.")
    try:
        with pymupdf.open(stream=data, filetype="pdf") as pdf:
            if pdf.needs_pass:
                raise HTTPException(400, "Password-protected PDFs are not supported.")
            pages = pdf.page_count
            if not 1 <= pages <= max_pages:
                raise HTTPException(400, f"PDF must have between 1 and {max_pages} pages.")
            if not any(page.get_text().strip() for page in pdf):
                raise HTTPException(400, "No text found in this PDF (scanned PDFs need OCR first).")
            return pages
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(400, "This PDF could not be read.") from e


@app.post("/ingest", dependencies=[Depends(require_admin)])
async def ingest(file: UploadFile = File(...)) -> dict:
    """Upload a PDF (admin key required), add it to the corpus and rebuild the index."""
    settings = get_settings()
    name = SAFE_NAME.sub("_", Path(file.filename or "").name).strip("._")[:100]
    if not name.lower().endswith(".pdf") or len(name) <= 4:
        raise HTTPException(400, "Only .pdf files are supported.")
    target = settings.pdf_dir / name
    if target.exists():
        raise HTTPException(409, f"A document named {name} already exists. Rename the file to add it.")

    max_bytes = settings.max_upload_mb * 1024 * 1024
    data = await file.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise HTTPException(413, f"File too large (max {settings.max_upload_mb} MB).")
    pages = await run_in_threadpool(validate_pdf, data, settings.max_upload_pages)

    if ingest_lock.locked():
        raise HTTPException(409, "Another upload is being indexed. Try again in a minute.")
    async with ingest_lock:
        target.write_bytes(data)
        p: RAGPipeline = state["pipeline"]
        try:
            stats = await run_in_threadpool(build_index, settings, [p.retriever.strategy], p.retriever.client)
        except Exception as e:
            target.unlink(missing_ok=True)
            raise HTTPException(500, "Indexing failed; the file was not added.") from e
        state["pipeline"] = RAGPipeline(settings, client=p.retriever.client)
    return {"added": name, "pages": pages, "chunks": stats}


# The web UI (web/index.html, app.js, styles.css) at "/". Mounted last so API routes win.
if WEB_DIR.is_dir():
    app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")
