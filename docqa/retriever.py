"""Retrieval: dense (Qdrant), sparse (BM25), hybrid (reciprocal rank fusion) and cross-encoder reranking."""

from __future__ import annotations

from qdrant_client import QdrantClient

from docqa.bm25 import BM25Index
from docqa.config import Settings, get_settings
from docqa.ingest import load_chunks
from docqa.models import Embedder, Reranker
from docqa.schema import Chunk, ScoredChunk
from docqa.vectorstore import VectorStore, make_client

MODES = ("dense", "bm25", "hybrid", "dense_rerank", "hybrid_rerank")


def reciprocal_rank_fusion(
    rankings: dict[str, list[tuple[str, float]]], k: int = 60
) -> list[tuple[str, float, dict[str, float]]]:
    """Fuse several ranked lists. score(d) = sum over lists of 1 / (k + rank(d)).

    RRF only uses ranks, so it does not care that BM25 scores and cosine
    similarities live on completely different scales.
    """
    fused: dict[str, float] = {}
    detail: dict[str, dict[str, float]] = {}
    for name, ranking in rankings.items():
        for rank, (item_id, score) in enumerate(ranking, start=1):
            fused[item_id] = fused.get(item_id, 0.0) + 1.0 / (k + rank)
            detail.setdefault(item_id, {})[name] = score
    order = sorted(fused.items(), key=lambda kv: kv[1], reverse=True)
    return [(item_id, score, detail[item_id]) for item_id, score in order]


class Retriever:
    def __init__(
        self,
        settings: Settings | None = None,
        strategy: str | None = None,
        client: QdrantClient | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.strategy = strategy or self.settings.chunk_strategy
        self.chunks: list[Chunk] = load_chunks(self.settings, self.strategy)
        self.by_id = {c.chunk_id: c for c in self.chunks}
        self.bm25 = BM25Index([c.embed_text for c in self.chunks])
        self.client = client or make_client(self.settings)
        self.store = VectorStore(self.client, self.strategy)
        self.embedder = Embedder(self.settings.embedding_model, self.settings.embedding_query_prefix)
        self.reranker = Reranker(self.settings.reranker_model)

    # ------------------------------------------------------------ primitives
    def dense(self, query: str, k: int) -> list[tuple[str, float]]:
        return self.store.search(self.embedder.embed_query(query), k)

    def sparse(self, query: str, k: int) -> list[tuple[str, float]]:
        return [(self.chunks[i].chunk_id, s) for i, s in self.bm25.search(query, k)]

    def rerank(self, query: str, candidates: list[ScoredChunk], k: int) -> list[ScoredChunk]:
        scores = self.reranker.score(query, [c.chunk.embed_text for c in candidates])
        for cand, s in zip(candidates, scores):
            cand.scores["rerank"] = s
            cand.score = s
        ranked = sorted(candidates, key=lambda c: c.score, reverse=True)[:k]
        for i, c in enumerate(ranked, start=1):
            c.rank = i
        return ranked

    # ------------------------------------------------------------ public API
    def retrieve(self, query: str, mode: str | None = None, k: int | None = None) -> list[ScoredChunk]:
        mode = mode or self.settings.retrieval_mode
        k = k or self.settings.top_k
        n = max(self.settings.candidate_k, k)
        if mode not in MODES:
            raise ValueError(f"Unknown retrieval mode {mode!r}; choose from {MODES}")

        if mode in ("dense", "dense_rerank"):
            hits = [(cid, s, {"dense": s}) for cid, s in self.dense(query, n)]
        elif mode == "bm25":
            hits = [(cid, s, {"bm25": s}) for cid, s in self.sparse(query, n)]
        else:
            hits = reciprocal_rank_fusion(
                {"dense": self.dense(query, n), "bm25": self.sparse(query, n)}, k=self.settings.rrf_k
            )[:n]

        candidates = [
            ScoredChunk(chunk=self.by_id[cid], score=score, rank=i, scores=dict(detail))
            for i, (cid, score, detail) in enumerate(hits, start=1)
        ]
        if mode.endswith("_rerank"):
            return self.rerank(query, candidates, k)
        return candidates[:k]
