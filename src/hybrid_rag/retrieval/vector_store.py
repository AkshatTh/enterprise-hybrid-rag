"""Qdrant vector store wrapper supporting in-memory, local disk, and remote server modes."""

from __future__ import annotations

import logging
import uuid
from typing import Literal

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointStruct,
    VectorParams,
)

from hybrid_rag.models import Chunk, SearchResult

logger = logging.getLogger(__name__)


def _stable_uuid(chunk_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, chunk_id))


class QdrantVectorStore:
    """Manages dense vector storage and filtered cosine similarity search in Qdrant."""

    def __init__(
        self,
        collection_name: str = "enterprise_docs",
        mode: Literal["local", "memory", "remote"] = "local",
        path: str = "./storage/qdrant",
        url: str = "http://localhost:6333",
        vector_dim: int = 384,
    ) -> None:
        self.collection_name = collection_name
        self.mode = mode
        self.vector_dim = vector_dim
        if mode == "memory":
            self.client = QdrantClient(location=":memory:")
        elif mode == "local":
            self.client = QdrantClient(path=path)
        else:
            self.client = QdrantClient(url=url)
        self._ensure_collection(vector_dim)

    def _ensure_collection(self, dim: int) -> None:
        existing = {c.name for c in self.client.get_collections().collections}
        if self.collection_name not in existing:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
            )
            self.vector_dim = dim

    def reset(self, vector_dim: int | None = None) -> None:
        dim = vector_dim or self.vector_dim
        existing = {c.name for c in self.client.get_collections().collections}
        if self.collection_name in existing:
            self.client.delete_collection(self.collection_name)
        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
        )
        self.vector_dim = dim

    def upsert_chunks(self, chunks: list[Chunk], embeddings: list[list[float]]) -> int:
        if not chunks:
            return 0
        dim = len(embeddings[0])
        if dim != self.vector_dim:
            logger.warning(
                "Embedding dimension changed (%d -> %d); recreating collection %s",
                self.vector_dim,
                dim,
                self.collection_name,
            )
            self.reset(vector_dim=dim)

        points = [
            PointStruct(
                id=_stable_uuid(chunk.chunk_id),
                vector=vec,
                payload=chunk.model_dump(),
            )
            for chunk, vec in zip(chunks, embeddings, strict=True)
        ]
        self.client.upsert(collection_name=self.collection_name, points=points)
        return len(points)

    def search(
        self,
        query_vector: list[float],
        top_k: int = 10,
        doc_type_filter: str | None = None,
    ) -> list[SearchResult]:
        if self.count() == 0:
            return []
        q_filter = None
        if doc_type_filter:
            q_filter = Filter(
                must=[FieldCondition(key="doc_type", match=MatchValue(value=doc_type_filter))]
            )
        response = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            query_filter=q_filter,
            limit=top_k,
            with_payload=True,
        )
        results: list[SearchResult] = []
        for rank, point in enumerate(response.points, start=1):
            payload = point.payload or {}
            chunk = Chunk.model_validate(payload)
            score = float(point.score)
            results.append(
                SearchResult(
                    chunk=chunk,
                    score=score,
                    dense_score=score,
                    dense_rank=rank,
                    retrieval_sources=["dense"],
                )
            )
        return results

    def count(self) -> int:
        existing = {c.name for c in self.client.get_collections().collections}
        if self.collection_name not in existing:
            return 0
        return int(self.client.count(collection_name=self.collection_name, exact=True).count)

    def existing_doc_hashes(self) -> set[str]:
        hashes: set[str] = set()
        if self.count() == 0:
            return hashes
        offset = None
        while True:
            points, offset = self.client.scroll(
                collection_name=self.collection_name,
                limit=256,
                offset=offset,
                with_payload=["metadata", "doc_id"],
                with_vectors=False,
            )
            for p in points:
                if p.payload and p.payload.get("doc_id"):
                    hashes.add(str(p.payload["doc_id"]))
            if offset is None:
                break
        return hashes

    def close(self) -> None:
        self.client.close()
