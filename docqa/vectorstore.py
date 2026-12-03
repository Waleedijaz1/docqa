"""Thin wrapper around Qdrant. Runs embedded (on disk, no server) or against a Qdrant server."""

from __future__ import annotations

import uuid

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from docqa.config import Settings


def make_client(settings: Settings) -> QdrantClient:
    if settings.qdrant_url:
        return QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key or None)
    settings.qdrant_path.mkdir(parents=True, exist_ok=True)
    return QdrantClient(path=str(settings.qdrant_path))


def collection_name(strategy: str) -> str:
    return f"docqa_{strategy}"


def point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


class VectorStore:
    def __init__(self, client: QdrantClient, strategy: str) -> None:
        self.client = client
        self.collection = collection_name(strategy)

    def recreate(self, dim: int) -> None:
        if self.client.collection_exists(self.collection):
            self.client.delete_collection(self.collection)
        self.client.create_collection(
            self.collection, vectors_config=VectorParams(size=dim, distance=Distance.COSINE)
        )

    def upsert(self, chunk_ids: list[str], vectors: np.ndarray, payloads: list[dict]) -> None:
        points = [
            PointStruct(id=point_id(cid), vector=vec.tolist(), payload=payload)
            for cid, vec, payload in zip(chunk_ids, vectors, payloads)
        ]
        for i in range(0, len(points), 256):
            self.client.upsert(self.collection, points=points[i : i + 256])

    def search(self, vector: np.ndarray, k: int) -> list[tuple[str, float]]:
        result = self.client.query_points(
            self.collection, query=vector.tolist(), limit=k, with_payload=["chunk_id"]
        )
        return [(p.payload["chunk_id"], float(p.score)) for p in result.points]
