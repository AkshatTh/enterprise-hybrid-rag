"""Unit tests for grounded generation, citation verification, and abstention."""

from __future__ import annotations

from hybrid_rag.generation.engine import RAGEngine, extract_verified_citations
from hybrid_rag.generation.llm import ExtractiveGroundedLLM
from hybrid_rag.models import Chunk, SearchResult
from hybrid_rag.retrieval.bm25 import BM25Index
from hybrid_rag.retrieval.embeddings import TfidfSvdEmbeddingProvider
from hybrid_rag.retrieval.reranker import LexicalOverlapReranker
from hybrid_rag.retrieval.retriever import HybridRetriever
from hybrid_rag.retrieval.vector_store import QdrantVectorStore


def _chunk(cid: str, source: str, content: str) -> Chunk:
    return Chunk(
        chunk_id=cid,
        doc_id=f"d-{cid}",
        source=source,
        title=source,
        doc_type="runbook",
        section="Remediation",
        chunk_index=0,
        content=content,
        char_count=len(content),
        content_hash=cid,
    )


def test_extract_verified_citations_filters_hallucinated_indices() -> None:
    results = [
        SearchResult(chunk=_chunk("c1", "a.md", "Evidence one."), score=0.9),
        SearchResult(chunk=_chunk("c2", "b.md", "Evidence two."), score=0.8),
    ]
    # [99] and [0] do not exist and must be dropped
    citations = extract_verified_citations("Fact A [1]. Bad [99]. Zero [0]. Fact B [2] [1].", results)
    assert [c.index for c in citations] == [1, 2]
    assert citations[0].source == "a.md"
    assert citations[1].source == "b.md"


def test_rag_engine_answers_with_citations_and_abstains_when_unrelated() -> None:
    store = QdrantVectorStore(mode="memory", vector_dim=32)
    bm25 = BM25Index()
    embedder = TfidfSvdEmbeddingProvider(dimension=32)
    retriever = HybridRetriever(store, bm25, embedder, reranker=LexicalOverlapReranker())
    retriever.index_chunks(
        [
            _chunk(
                "tls",
                "tls_runbook.md",
                "Rotate expiring TLS certificates 14 days before expiry using cert-manager renew command.",
            ),
            _chunk(
                "kafka",
                "kafka_runbook.md",
                "Resolve Kafka consumer lag by scaling consumer group replicas and inspecting partition skew.",
            ),
        ]
    )

    engine = RAGEngine(retriever=retriever, llm=ExtractiveGroundedLLM(), min_retrieval_score=0.1)

    ans = engine.query("How do I rotate expiring TLS certificates?", mode="hybrid_rerank", top_k=2)
    assert not ans.abstained
    assert "cert-manager" in ans.answer
    assert len(ans.citations) >= 1
    assert ans.citations[0].source == "tls_runbook.md"

    unk = engine.query("What is the cafeteria pizza menu for Friday?", mode="hybrid_rerank", top_k=2)
    assert unk.abstained
    assert unk.citations == []
