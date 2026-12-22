"""End-to-end RAG engine combining hybrid retrieval, grounded generation, and citation verification."""

from __future__ import annotations

import re
import time
import uuid

from hybrid_rag.generation.llm import LLMProvider
from hybrid_rag.generation.prompts import ABSTENTION_TEXT
from hybrid_rag.models import (
    Citation,
    LatencyBreakdown,
    QueryResponse,
    RetrievalMode,
    SearchResult,
)
from hybrid_rag.retrieval.retriever import HybridRetriever

_CITE_NUM_RE = re.compile(r"\[(\d+)\]")


def extract_verified_citations(answer: str, results: list[SearchResult]) -> list[Citation]:
    """Build citation objects only for valid `[N]` indices present in the answer."""
    cited_indices: list[int] = []
    for raw in _CITE_NUM_RE.findall(answer):
        idx = int(raw)
        if 1 <= idx <= len(results) and idx not in cited_indices:
            cited_indices.append(idx)

    citations: list[Citation] = []
    for idx in cited_indices:
        res = results[idx - 1]
        excerpt = res.chunk.content.strip().replace("\n", " ")
        if len(excerpt) > 260:
            excerpt = excerpt[:257] + "..."
        citations.append(
            Citation(
                index=idx,
                chunk_id=res.chunk.chunk_id,
                source=res.chunk.source,
                title=res.chunk.title,
                section=res.chunk.section,
                excerpt=excerpt,
                score=round(res.score, 4),
            )
        )
    return citations


class RAGEngine:
    """Executes the full Retrieve -> Rerank -> Generate -> Verify Citations pipeline."""

    def __init__(
        self,
        retriever: HybridRetriever,
        llm: LLMProvider,
        min_retrieval_score: float = 0.08,
    ) -> None:
        self.retriever = retriever
        self.llm = llm
        self.min_retrieval_score = min_retrieval_score

    def _should_abstain_early(self, results: list[SearchResult], mode: RetrievalMode) -> bool:
        if not results:
            return True
        top = results[0]
        # Rerank scores are calibrated probabilities in [0, 1]
        if top.rerank_score is not None:
            return top.rerank_score < self.min_retrieval_score
        # RRF scores have max ~2/(k+1) ~= 0.0328 when k=60, so never apply 0.08 threshold to RRF
        if mode == "hybrid":
            return False
        if mode == "dense" and top.dense_score is not None:
            return top.dense_score < self.min_retrieval_score
        return False

    def query(
        self,
        question: str,
        mode: RetrievalMode = "hybrid_rerank",
        top_k: int = 5,
        doc_type_filter: str | None = None,
        request_id: str | None = None,
    ) -> QueryResponse:
        req_id = request_id or uuid.uuid4().hex[:12]
        t_start = time.perf_counter()

        results, retrieval_ms, rerank_ms = self.retriever.retrieve(
            query=question,
            mode=mode,
            top_k=top_k,
            doc_type_filter=doc_type_filter,
        )

        if self._should_abstain_early(results, mode):
            total_ms = (time.perf_counter() - t_start) * 1000.0
            return QueryResponse(
                request_id=req_id,
                question=question,
                answer=ABSTENTION_TEXT,
                abstained=True,
                mode=mode,
                llm_provider=self.llm.provider_name,
                citations=[],
                retrieved=results,
                latency=LatencyBreakdown(
                    retrieval_ms=round(retrieval_ms, 2),
                    rerank_ms=round(rerank_ms, 2),
                    generation_ms=0.0,
                    total_ms=round(total_ms, 2),
                ),
            )

        t_gen = time.perf_counter()
        answer = self.llm.generate(question=question, results=results)
        generation_ms = (time.perf_counter() - t_gen) * 1000.0

        abstained = ABSTENTION_TEXT.lower()[:40] in answer.lower()
        citations = [] if abstained else extract_verified_citations(answer, results)
        total_ms = (time.perf_counter() - t_start) * 1000.0

        return QueryResponse(
            request_id=req_id,
            question=question,
            answer=answer,
            abstained=abstained,
            mode=mode,
            llm_provider=self.llm.provider_name,
            citations=citations,
            retrieved=results,
            latency=LatencyBreakdown(
                retrieval_ms=round(retrieval_ms, 2),
                rerank_ms=round(rerank_ms, 2),
                generation_ms=round(generation_ms, 2),
                total_ms=round(total_ms, 2),
            ),
        )
