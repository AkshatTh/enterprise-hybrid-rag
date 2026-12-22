"""Unit tests for BM25 tokenization, RRF fusion math, and HybridRetriever modes."""

from __future__ import annotations

from hybrid_rag.models import Chunk, SearchResult
from hybrid_rag.retrieval.bm25 import BM25Index, tokenize_technical
from hybrid_rag.retrieval.embeddings import TfidfSvdEmbeddingProvider
from hybrid_rag.retrieval.fusion import reciprocal_rank_fusion
from hybrid_rag.retrieval.reranker import LexicalOverlapReranker
from hybrid_rag.retrieval.retriever import HybridRetriever
from hybrid_rag.retrieval.vector_store import QdrantVectorStore


def _make_chunk(cid: str, source: str, content: str, doc_type: str = "runbook") -> Chunk:
    return Chunk(
        chunk_id=cid,
        doc_id=f"doc-{cid}",
        source=source,
        title=source,
        doc_type=doc_type,
        section="Test",
        chunk_index=0,
        content=content,
        char_count=len(content),
        content_hash=cid,
    )


def test_tokenize_technical_preserves_codes_and_subtokens() -> None:
    tokens = tokenize_technical("Check ERR_REDIS_TIMEOUT on HTTP-503 pod crash")
    assert "err_redis_timeout" in tokens
    assert "redis" in tokens
    assert "http-503" in tokens
    assert "503" in tokens


def test_rrf_fusion_boosts_consensus_documents() -> None:
    c1 = _make_chunk("c1", "a.md", "chunk one")
    c2 = _make_chunk("c2", "b.md", "chunk two")
    c3 = _make_chunk("c3", "c.md", "chunk three")

    dense = [
        SearchResult(chunk=c1, score=0.95, dense_score=0.95, dense_rank=1),
        SearchResult(chunk=c2, score=0.88, dense_score=0.88, dense_rank=2),
    ]
    bm25 = [
        SearchResult(chunk=c2, score=12.4, bm25_score=12.4, bm25_rank=1),
        SearchResult(chunk=c3, score=10.1, bm25_score=10.1, bm25_rank=2),
    ]

    fused = reciprocal_rank_fusion(dense, bm25, rrf_k=60, top_k=3)
    # c2 appears in BOTH lists (rank 2 + rank 1), so it must outrank c1 (rank 1 only)
    assert fused[0].chunk.chunk_id == "c2"
    assert fused[0].dense_rank == 2
    assert fused[0].bm25_rank == 1
    assert set(fused[0].retrieval_sources) == {"dense", "bm25"}


def test_hybrid_retriever_all_modes_and_filter() -> None:
    chunks = [
        _make_chunk(
            "k8s",
            "k8s.md",
            "Kubernetes CrashLoopBackOff exit code 137 indicates OOMKilled container memory limit exceeded.",
            doc_type="runbook",
        ),
        _make_chunk(
            "redis",
            "redis.md",
            "Redis cache stampede triggers ERR_REDIS_TIMEOUT when synchronized session TTLs expire simultaneously.",
            doc_type="incident_ticket",
        ),
        _make_chunk(
            "pg",
            "pg.md",
            "PostgreSQL streaming replication lag checked via pg_stat_replication write_lag and replay_lag columns.",
            doc_type="runbook",
        ),
    ]

    store = QdrantVectorStore(mode="memory", vector_dim=32)
    bm25 = BM25Index()
    embedder = TfidfSvdEmbeddingProvider(dimension=32)
    reranker = LexicalOverlapReranker()
    retriever = HybridRetriever(store, bm25, embedder, reranker=reranker)
    retriever.index_chunks(chunks)

    for mode in ("dense", "bm25", "hybrid", "hybrid_rerank"):
        hits, ret_ms, rr_ms = retriever.retrieve("ERR_REDIS_TIMEOUT cache stampede", mode=mode, top_k=2)
        assert len(hits) >= 1
        assert hits[0].chunk.chunk_id == "redis"
        assert ret_ms >= 0.0
        if mode == "hybrid_rerank":
            assert rr_ms >= 0.0

    # Metadata filter restricts results to runbooks only
    filtered, _, _ = retriever.retrieve("ERR_REDIS_TIMEOUT", mode="hybrid", top_k=3, doc_type_filter="runbook")
    assert all(r.chunk.doc_type == "runbook" for r in filtered)
