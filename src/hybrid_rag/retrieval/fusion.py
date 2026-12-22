"""Reciprocal Rank Fusion (RRF) for merging heterogeneous ranked result lists."""

from __future__ import annotations

from hybrid_rag.models import SearchResult


def reciprocal_rank_fusion(
    dense_results: list[SearchResult],
    bm25_results: list[SearchResult],
    rrf_k: int = 60,
    dense_weight: float = 1.0,
    bm25_weight: float = 1.0,
    top_k: int = 10,
) -> list[SearchResult]:
    """Fuse dense vector and sparse BM25 rankings using weighted RRF.

    Formula:
        RRF(d) = sum_r ( weight_r / (rrf_k + rank_r(d)) )

    Rank-based fusion avoids score-scale mismatch between cosine similarity
    (bounded in [-1, 1]) and unbounded BM25 TF-IDF scores.
    """
    fused: dict[str, SearchResult] = {}

    for rank, item in enumerate(dense_results, start=1):
        cid = item.chunk.chunk_id
        contrib = dense_weight / (rrf_k + rank)
        fused[cid] = SearchResult(
            chunk=item.chunk,
            score=contrib,
            dense_score=item.dense_score,
            bm25_score=None,
            rrf_score=contrib,
            dense_rank=rank,
            bm25_rank=None,
            retrieval_sources=["dense"],
        )

    for rank, item in enumerate(bm25_results, start=1):
        cid = item.chunk.chunk_id
        contrib = bm25_weight / (rrf_k + rank)
        if cid in fused:
            existing = fused[cid]
            new_score = (existing.rrf_score or 0.0) + contrib
            sources = list(existing.retrieval_sources)
            if "bm25" not in sources:
                sources.append("bm25")
            fused[cid] = existing.model_copy(
                update={
                    "score": new_score,
                    "rrf_score": new_score,
                    "bm25_score": item.bm25_score,
                    "bm25_rank": rank,
                    "retrieval_sources": sources,
                }
            )
        else:
            fused[cid] = SearchResult(
                chunk=item.chunk,
                score=contrib,
                dense_score=None,
                bm25_score=item.bm25_score,
                rrf_score=contrib,
                dense_rank=None,
                bm25_rank=rank,
                retrieval_sources=["bm25"],
            )

    ranked = sorted(
        fused.values(),
        key=lambda r: (r.rrf_score or 0.0, r.dense_score or -1.0, r.bm25_score or -1.0),
        reverse=True,
    )
    return ranked[:top_k]
