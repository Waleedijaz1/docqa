"""End-to-end RAG pipeline: retrieve -> generate -> cite."""

from __future__ import annotations

import time

from qdrant_client import QdrantClient

from docqa.config import Settings, get_settings
from docqa.generator import generate_answer
from docqa.ingest import load_documents
from docqa.retriever import Retriever
from docqa.schema import Answer


class RAGPipeline:
    def __init__(
        self,
        settings: Settings | None = None,
        strategy: str | None = None,
        client: QdrantClient | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.retriever = Retriever(self.settings, strategy=strategy, client=client)
        self.docs = load_documents(self.settings)

    def ask(self, question: str, mode: str | None = None, k: int | None = None) -> Answer:
        t0 = time.perf_counter()
        contexts = self.retriever.retrieve(question, mode=mode, k=k)
        t1 = time.perf_counter()
        answer, citations, abstained, model = generate_answer(question, contexts, self.settings, self.docs)
        t2 = time.perf_counter()
        return Answer(
            question=question,
            answer=answer,
            citations=citations,
            contexts=contexts,
            abstained=abstained,
            model=model,
            latency_ms={"retrieval": (t1 - t0) * 1000, "generation": (t2 - t1) * 1000},
        )
