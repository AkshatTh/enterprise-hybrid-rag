"""Unified HybridRetriever coordinating Dense, BM25, RRF fusion, and Cross-Encoder reranking."""

from __future__ import annotations

import logging
import time
from typing import Any

from hybrid_rag.models import Chunk, RetrievalMode, SearchResult
from hybrid_rag.retrieval.bm25 import BM25Index
from hybrid_rag.retrieval.embeddings import EmbeddingProvider, TfidfSvdEmbeddingProvider
from hybrid_rag.retrieval.fusion import reciprocal_rank_fusion
from hybrid_rag.retrieval.reranker import Reranker
from hybrid_rag.retrieval.vector_store import QdrantVectorStore

logger = logging.getLogger(__name__)


class HybridRetriever:
    """Manages synchronized Dense + BM25 indices and executes selectable retrieval modes."""

    def __init__(
        self,
        vector_store: QdrantVectorStore,
        bm25_index: BM25Index,
        embedding_provider: EmbeddingProvider,
        reranker: Reranker | None = None,
        top_k_dense: int = 15,
        top_k_bm25: int = 15,
        rrf_k: int = 60,
        dense_weight: float = 1.0,
        bm25_weight: float = 1.0,
    ) -> None:
        self.vector_store = vector_store
        self.bm25_index = bm25_index
        self.embedding_provider = embedding_provider
        self.reranker = reranker
        self.top_k_dense = top_k_dense
        self.top_k_bm25 = top_k_bm25
        self.rrf_k = rrf_k
        self.dense_weight = dense_weight
        self.bm25_weight = bm25_weight

    def reset(self) -> None:
        self.bm25_index.reset()
        self.vector_store.reset(vector_dim=self.embedding_provider.dimension)

    def existing_doc_hashes(self) -> set[str]:
        return self.bm25_index.existing_doc_hashes()

    def index_chunks(self, chunks: list[Chunk]) -> int:
        if not chunks:
            return 0
        # For TF-IDF+SVD fallback, refit on full corpus so vocabulary stays consistent
        if isinstance(self.embedding_provider, TfidfSvdEmbeddingProvider):
            combined_chunks = self.bm25_index.all_chunks() + chunks
            self.embedding_provider.fit([c.content for c in combined_chunks])
            existing_count = self.vector_store.count()
            if existing_count > 0:
                self.vector_store.reset(vector_dim=self.embedding_provider.dimension)
                all_vectors = self.embedding_provider.embed_documents([c.content for c in combined_chunks])
                self.vector_store.upsert_chunks(combined_chunks, all_vectors)
            else:
                vectors = self.embedding_provider.embed_documents([c.content for c in chunks])
                self.vector_store.upsert_chunks(chunks, vectors)
        else:
            vectors = self.embedding_provider.embed_documents([c.content for c in chunks])
            self.vector_store.upsert_chunks(chunks, vectors)

        # Track document content hashes via metadata for SHA-256 deduplication across re-ingests
        doc_hashes = [str(c.metadata.get("doc_content_hash", c.doc_id)) for c in chunks]
        self.bm25_index.add_chunks(chunks, doc_content_hashes=doc_hashes)
        return len(chunks)

    def retrieve(
        self,
        query: str,
        mode: RetrievalMode = "hybrid_rerank",
        top_k: int = 5,
        doc_type_filter: str | None = None,
    ) -> tuple[list[SearchResult], float, float]:
        """Run retrieval returning `(results, retrieval_ms, rerank_ms)`."""
        t_ret = time.perf_counter()
        rerank_ms = 0.0

        if mode == "dense":
            q_vec = self.embedding_provider.embed_query(query)
            results = self.vector_store.search(q_vec, top_k=top_k, doc_type_filter=doc_type_filter)
            return results, (time.perf_counter() - t_ret) * 1000.0, 0.0

        if mode == "bm25":
            results = self.bm25_index.search(query, top_k=top_k, doc_type_filter=doc_type_filter)
            return results, (time.perf_counter() - t_ret) * 1000.0, 0.0

        # Hybrid RRF retrieval
        q_vec = self.embedding_provider.embed_query(query)
        dense_hits = self.vector_store.search(
            q_vec,
            top_k=max(self.top_k_dense, top_k),
            doc_type_filter=doc_type_filter,
        )
        bm25_hits = self.bm25_index.search(
            query,
            top_k=max(self.top_k_bm25, top_k),
            doc_type_filter=doc_type_filter,
        )
        fused = reciprocal_rank_fusion(
            dense_results=dense_hits,
            bm25_results=bm25_hits,
            rrf_k=self.rrf_k,
            dense_weight=self.dense_weight,
            bm25_weight=self.bm25_weight,
            top_k=max(top_k * 3, 15) if mode == "hybrid_rerank" else top_k,
        )
        retrieval_ms = (time.perf_counter() - t_ret) * 1000.0

        if mode == "hybrid" or self.reranker is None:
            return fused[:top_k], retrieval_ms, 0.0

        t_rr = time.perf_counter()
        reranked = self.reranker.rerank(query=query, candidates=fused, top_k=top_k)
        rerank_ms = (time.perf_counter() - t_rr) * 1000.0
        return reranked, retrieval_ms, rerank_ms

    def stats(self) -> dict[str, Any]:
        return {
            "vector_count": self.vector_store.count(),
            "bm25_count": self.bm25_index.count(),
            "collection": self.vector_store.collection_name,
            "qdrant_mode": self.vector_store.mode,
            "embedding_model": self.embedding_provider.model_name,
            "reranker_model": self.reranker.model_name if self.reranker else "none",
        }
