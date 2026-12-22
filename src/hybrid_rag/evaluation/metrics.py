"""Deterministic IR & RAGAS-style evaluation metrics for benchmarking RAG pipelines."""

from __future__ import annotations

import math
import re

from hybrid_rag.models import EvalSample, EvalSampleResult, QueryResponse
from hybrid_rag.retrieval.bm25 import tokenize_technical

_CITE_RE = re.compile(r"\[(\d+)\]")
_LINE_SPLIT_RE = re.compile(r"\n+|(?<=[.!?])\s+")


def _normalize_source(source: str) -> str:
    return source.replace("\\", "/").lower().strip()


def _is_relevant_source(source: str, expected: list[str]) -> bool:
    norm = _normalize_source(source)
    return any(norm == _normalize_source(exp) or norm.endswith("/" + _normalize_source(exp)) for exp in expected)


def _unique_sources_in_order(sources: list[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for s in sources:
        norm = _normalize_source(s)
        if norm not in seen:
            seen.add(norm)
            ordered.append(s)
    return ordered


def hit_at_k(retrieved_sources: list[str], expected_sources: list[str]) -> float:
    if not expected_sources:
        return 1.0
    return 1.0 if any(_is_relevant_source(s, expected_sources) for s in retrieved_sources) else 0.0


def recall_at_k(retrieved_sources: list[str], expected_sources: list[str]) -> float:
    if not expected_sources:
        return 1.0
    matched = sum(
        1 for exp in expected_sources if any(_is_relevant_source(s, [exp]) for s in retrieved_sources)
    )
    return matched / len(expected_sources)


def precision_at_k(retrieved_sources: list[str], expected_sources: list[str]) -> float:
    if not retrieved_sources:
        return 0.0
    if not expected_sources:
        return 0.0
    hits = sum(1 for s in retrieved_sources if _is_relevant_source(s, expected_sources))
    return hits / len(retrieved_sources)


def mrr_score(retrieved_sources: list[str], expected_sources: list[str]) -> float:
    if not expected_sources:
        return 1.0
    for rank, s in enumerate(retrieved_sources, start=1):
        if _is_relevant_source(s, expected_sources):
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved_sources: list[str], expected_sources: list[str]) -> float:
    """Binary NDCG@K deduplicated by source so repeated chunks don't inflate gain."""
    if not expected_sources:
        return 1.0
    seen_expected: set[str] = set()
    dcg = 0.0
    for rank, s in enumerate(retrieved_sources, start=1):
        for exp in expected_sources:
            key = _normalize_source(exp)
            if key not in seen_expected and _is_relevant_source(s, [exp]):
                dcg += 1.0 / math.log2(rank + 1)
                seen_expected.add(key)
                break
    ideal_hits = min(len(expected_sources), len(retrieved_sources))
    if ideal_hits == 0:
        return 0.0
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def context_precision(retrieved_sources: list[str], expected_sources: list[str]) -> float:
    """Average-Precision-style Context Precision rewarding relevant docs ranked earlier."""
    if not expected_sources or not retrieved_sources:
        return 0.0
    relevant_so_far = 0
    prec_sum = 0.0
    for rank, s in enumerate(retrieved_sources, start=1):
        if _is_relevant_source(s, expected_sources):
            relevant_so_far += 1
            prec_sum += relevant_so_far / rank
    return prec_sum / relevant_so_far if relevant_so_far > 0 else 0.0


def context_recall(retrieved_texts: list[str], expected_keywords: list[str], reference_answer: str) -> float:
    """Measures how much required reference evidence is present in retrieved chunks."""
    combined = " ".join(retrieved_texts).lower()
    if expected_keywords:
        hits = sum(1 for kw in expected_keywords if kw.lower() in combined)
        return hits / len(expected_keywords)
    ref_tokens = set(tokenize_technical(reference_answer))
    if not ref_tokens:
        return 1.0
    ctx_tokens = set(tokenize_technical(combined))
    return len(ref_tokens & ctx_tokens) / len(ref_tokens)


def faithfulness_score(answer: str, retrieved_texts: list[str], abstained: bool, is_answerable: bool) -> float:
    """Claim-level grounding ratio: fraction of answer sentences supported by retrieved text."""
    if not is_answerable:
        return 1.0 if abstained else 0.0
    if abstained or not answer.strip():
        return 0.0
    ctx_tokens = set(tokenize_technical(" ".join(retrieved_texts)))
    if not ctx_tokens:
        return 0.0

    claims = []
    for raw in _LINE_SPLIT_RE.split(answer):
        cleaned = _CITE_RE.sub("", raw).lstrip("-* ").strip()
        if len(cleaned) >= 10:
            claims.append(cleaned)
    if not claims:
        return 0.0

    supported = 0
    for claim in claims:
        c_tokens = set(tokenize_technical(claim))
        if not c_tokens:
            supported += 1
            continue
        overlap = len(c_tokens & ctx_tokens) / len(c_tokens)
        if overlap >= 0.65:
            supported += 1
    return supported / len(claims)


def answer_relevancy(
    answer: str,
    reference_answer: str,
    expected_keywords: list[str],
    abstained: bool,
    is_answerable: bool,
) -> float:
    """Combines keyword coverage and reference-answer token recall."""
    if not is_answerable:
        return 1.0 if abstained else 0.0
    if abstained or not answer.strip():
        return 0.0

    ans_lower = answer.lower()
    ans_tokens = set(tokenize_technical(answer))
    ref_tokens = set(tokenize_technical(reference_answer))

    ref_recall = len(ans_tokens & ref_tokens) / len(ref_tokens) if ref_tokens else 1.0
    if expected_keywords:
        kw_cov = sum(1 for kw in expected_keywords if kw.lower() in ans_lower) / len(expected_keywords)
        return 0.6 * kw_cov + 0.4 * ref_recall
    return ref_recall


def citation_validity(answer: str, num_retrieved: int, abstained: bool, is_answerable: bool) -> float:
    """Fraction of inline `[N]` citations pointing to valid retrieved chunks."""
    if not is_answerable:
        return 1.0 if abstained else 0.0
    if abstained:
        return 0.0
    matches = [int(m) for m in _CITE_RE.findall(answer)]
    if not matches:
        return 0.0
    valid = sum(1 for idx in matches if 1 <= idx <= num_retrieved)
    return valid / len(matches)


def evaluate_sample(sample: EvalSample, response: QueryResponse) -> EvalSampleResult:
    """Compute all retrieval and generation metrics for one golden QA sample."""
    retrieved_sources = [r.chunk.source for r in response.retrieved]
    retrieved_texts = [r.chunk.content for r in response.retrieved]

    if sample.is_answerable:
        h_k = hit_at_k(retrieved_sources, sample.expected_sources)
        r_k = recall_at_k(retrieved_sources, sample.expected_sources)
        p_k = precision_at_k(retrieved_sources, sample.expected_sources)
        mrr = mrr_score(retrieved_sources, sample.expected_sources)
        ndcg = ndcg_at_k(retrieved_sources, sample.expected_sources)
        ctx_p = context_precision(retrieved_sources, sample.expected_sources)
        ctx_r = context_recall(retrieved_texts, sample.expected_keywords, sample.reference_answer)
    else:
        # For unanswerable questions, abstention is the desired behavior
        ok = 1.0 if response.abstained else 0.0
        h_k = r_k = p_k = mrr = ndcg = ctx_p = ctx_r = ok

    faith = faithfulness_score(response.answer, retrieved_texts, response.abstained, sample.is_answerable)
    rel = answer_relevancy(
        response.answer,
        sample.reference_answer,
        sample.expected_keywords,
        response.abstained,
        sample.is_answerable,
    )
    cite = citation_validity(response.answer, len(response.retrieved), response.abstained, sample.is_answerable)

    return EvalSampleResult(
        id=sample.id,
        category=sample.category,
        is_answerable=sample.is_answerable,
        abstained=response.abstained,
        retrieved_sources=_unique_sources_in_order(retrieved_sources),
        hit_at_k=round(h_k, 4),
        recall_at_k=round(r_k, 4),
        precision_at_k=round(p_k, 4),
        mrr=round(mrr, 4),
        ndcg_at_k=round(ndcg, 4),
        context_precision=round(ctx_p, 4),
        context_recall=round(ctx_r, 4),
        faithfulness=round(faith, 4),
        answer_relevancy=round(rel, 4),
        citation_validity=round(cite, 4),
        latency_ms=response.latency.total_ms,
    )
