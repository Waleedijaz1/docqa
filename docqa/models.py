"""Lazy-loaded open-source models: the bi-encoder (embeddings) and the cross-encoder (reranker)."""

from __future__ import annotations

from functools import lru_cache

import numpy as np


@lru_cache(maxsize=2)
def _sentence_transformer(name: str):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(name, device="cpu")


@lru_cache(maxsize=2)
def _cross_encoder(name: str):
    from sentence_transformers import CrossEncoder

    return CrossEncoder(name, device="cpu")


class Embedder:
    def __init__(self, model_name: str, query_prefix: str = "") -> None:
        self.model_name = model_name
        self.query_prefix = query_prefix

    @property
    def model(self):
        return _sentence_transformer(self.model_name)

    @property
    def dim(self) -> int:
        return self.model.get_sentence_embedding_dimension()

    def embed_documents(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        return self.model.encode(
            texts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=len(texts) > 64
        )

    def embed_query(self, text: str) -> np.ndarray:
        return self.model.encode([self.query_prefix + text], normalize_embeddings=True)[0]


class Reranker:
    def __init__(self, model_name: str) -> None:
        self.model_name = model_name

    def score(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        model = _cross_encoder(self.model_name)
        return [float(s) for s in model.predict([(query, p) for p in passages])]
