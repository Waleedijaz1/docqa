"""FastAPI service.

Run:  uvicorn api.main:app --reload
Docs: http://localhost:8000/docs
"""

from __future__ import annotations

import shutil
from contextlib import asynccontextmanager
from dataclasses import asdict
from typing import Literal

import anthropic
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from docqa.config import get_settings
from docqa.generator import use_llm
from docqa.ingest import build_index
from docqa.llm import LLMError
from docqa.pipeline import RAGPipeline

Mode = Literal["dense", "bm25", "hybrid", "dense_rerank", "hybrid_rerank"]
state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    state["pipeline"] = RAGPipeline(settings)
    yield
    state.clear()


app = FastAPI(
    title="DocQA",
    description="Question answering over HR policy PDFs with hybrid retrieval, reranking and cited answers.",
    version="1.0.0",
    lifespan=lifespan,
)


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000, examples=["How many days of paternity leave do I get?"])
    mode: Mode | None = None
    top_k: int | None = Field(None, ge=1, le=20)


class ContextOut(BaseModel):
    rank: int
    score: float
    scores: dict[str, float]
    chunk_id: str
    title: str
    source: str
    section: str
    pages: list[int]
    text: str


class CitationOut(BaseModel):
    number: int
    chunk_id: str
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
            title=sc.chunk.title,
            source=sc.chunk.source,
            section=sc.chunk.section,
            pages=sc.chunk.pages,
            text=sc.chunk.text,
        )
        for i, sc in enumerate(scored, start=1)
    ]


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
    }


@app.get("/documents")
def documents() -> list[dict]:
    p: RAGPipeline = state["pipeline"]
    return [
        {"doc_id": d.doc_id, "title": d.title, "source": d.source, "pages": d.blocks[-1].page if d.blocks else 0}
        for d in p.docs.values()
    ]


@app.post("/retrieve", response_model=list[ContextOut])
async def retrieve(req: QueryRequest) -> list[ContextOut]:
    p: RAGPipeline = state["pipeline"]
    scored = await run_in_threadpool(p.retriever.retrieve, req.question, req.mode, req.top_k)
    return _contexts(scored)


@app.post("/query", response_model=QueryResponse)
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


@app.post("/ingest")
async def ingest(file: UploadFile = File(...)) -> dict:
    """Upload a PDF, add it to the corpus and rebuild the index."""
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(400, "Only PDF files are supported.")
    settings = get_settings()
    target = settings.pdf_dir / file.filename.replace("/", "_").replace("\\", "_")
    with target.open("wb") as f:
        shutil.copyfileobj(file.file, f)

    p: RAGPipeline = state["pipeline"]
    stats = await run_in_threadpool(build_index, settings, [p.retriever.strategy], p.retriever.client)
    state["pipeline"] = RAGPipeline(settings, client=p.retriever.client)
    return {"added": target.name, "chunks": stats}
