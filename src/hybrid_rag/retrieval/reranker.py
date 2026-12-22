"""Cross-Encoder neural reranker (FastEmbed ONNX) and deterministic lexical fallback."""

from __future__ import annotations

import logging
import math
import threading
from typing import Protocol

from hybrid_rag.models import SearchResult
from hybrid_rag.retrieval.bm25 import tokenize_technical

logger = logging.getLogger(__name__)


class Reranker(Protocol):
    """Protocol for second-stage passage reranking."""

    model_name: str

    def rerank(self, query: str, candidates: list[SearchResult], top_k: int = 5) -> list[SearchResult]: ...


class FastEmbedReranker:
    """Neural Cross-Encoder reranker via `fastembed.rerank.cross_encoder.TextCrossEncoder`."""

    def __init__(self, model_name: str = "Xenova/ms-marco-MiniLM-L-6-v2") -> None:
        self.model_name = model_name
        self._model = None
        self._lock = threading.Lock()

    def _ensure_model(self):
        if self._model is None:
            with self._lock:
                if self._model is None:
                    from fastembed.rerank.cross_encoder import TextCrossEncoder

                    logger.info("Loading Cross-Encoder reranker: %s", self.model_name)
                    self._model = TextCrossEncoder(model_name=self.model_name)
        return self._model

    def rerank(self, query: str, candidates: list[SearchResult], top_k: int = 5) -> list[SearchResult]:
        if not candidates:
            return []
        model = self._ensure_model()
        docs = [c.chunk.content for c in candidates]
        raw_scores = [float(s) for s in model.rerank(query, docs)]
        reranked: list[SearchResult] = []
        for cand, raw in zip(candidates, raw_scores, strict=True):
            # Sigmoid maps unbounded logits to intuitive [0, 1] relevance scores
            prob = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, raw))))
            sources = list(cand.retrieval_sources)
            if "cross_encoder" not in sources:
                sources.append("cross_encoder")
            reranked.append(
                cand.model_copy(
                    update={
                        "score": prob,
                        "rerank_score": prob,
                        "retrieval_sources": sources,
                    }
                )
            )
        reranked.sort(key=lambda r: r.rerank_score or 0.0, reverse=True)
        return reranked[:top_k]


class LexicalOverlapReranker:
    """Fast deterministic token-coverage + bigram reranker for offline/CI tests."""

    def __init__(self) -> None:
        self.model_name = "lexical-overlap-reranker"

    def rerank(self, query: str, candidates: list[SearchResult], top_k: int = 5) -> list[SearchResult]:
        if not candidates:
            return []
        q_tokens = tokenize_technical(query)
        q_set = set(q_tokens)
        q_bigrams = set(zip(q_tokens, q_tokens[1:], strict=False))

        reranked: list[SearchResult] = []
        for cand in candidates:
            d_tokens = tokenize_technical(cand.chunk.content)
            d_set = set(d_tokens)
            d_bigrams = set(zip(d_tokens, d_tokens[1:], strict=False))
            unigram_cov = len(q_set & d_set) / len(q_set) if q_set else 0.0
            bigram_cov = len(q_bigrams & d_bigrams) / len(q_bigrams) if q_bigrams else 0.0
            rrf_norm = min(1.0, (cand.rrf_score or cand.score) * 30.0)
            combined = 0.55 * unigram_cov + 0.25 * bigram_cov + 0.20 * rrf_norm
            sources = list(cand.retrieval_sources)
            if "lexical_rerank" not in sources:
                sources.append("lexical_rerank")
            reranked.append(
                cand.model_copy(
                    update={
                        "score": round(combined, 6),
                        "rerank_score": round(combined, 6),
                        "retrieval_sources": sources,
                    }
                )
            )
        reranked.sort(key=lambda r: r.rerank_score or 0.0, reverse=True)
        return reranked[:top_k]


def create_reranker(provider: str, model_name: str = "Xenova/ms-marco-MiniLM-L-6-v2") -> Reranker | None:
    """Factory creating the configured reranker backend."""
    if provider == "fastembed":
        return FastEmbedReranker(model_name=model_name)
    if provider == "lexical":
        return LexicalOverlapReranker()
    if provider == "none":
        return None
    raise ValueError(f"Unsupported reranker provider: {provider}")
