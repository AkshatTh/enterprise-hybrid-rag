"""Unit tests for IR and RAGAS-style evaluation metrics."""

from __future__ import annotations

import math

from hybrid_rag.evaluation.metrics import (
    citation_validity,
    context_precision,
    context_recall,
    faithfulness_score,
    hit_at_k,
    mrr_score,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)


def test_retrieval_metrics_exact_values() -> None:
    retrieved = ["noise.md", "target_a.md", "noise2.md", "target_b.md"]
    expected = ["target_a.md", "target_b.md"]

    assert hit_at_k(retrieved, expected) == 1.0
    assert recall_at_k(retrieved, expected) == 1.0
    assert precision_at_k(retrieved, expected) == 0.5
    assert mrr_score(retrieved, expected) == 0.5

    # DCG = 1/log2(2+1) + 1/log2(4+1); IDCG = 1/log2(2) + 1/log2(3)
    expected_ndcg = (1.0 / math.log2(3) + 1.0 / math.log2(5)) / (1.0 / math.log2(2) + 1.0 / math.log2(3))
    assert math.isclose(ndcg_at_k(retrieved, expected), expected_ndcg, rel_tol=1e-6)

    # Context precision: (1/2 + 2/4) / 2 = 0.5
    assert math.isclose(context_precision(retrieved, expected), 0.5, rel_tol=1e-6)


def test_context_recall_and_faithfulness() -> None:
    ctx = ["Increase memory limit to 2Gi when Kubernetes exits with code 137 OOMKilled."]
    assert context_recall(ctx, ["2Gi", "137", "OOMKilled"], "ref") == 1.0
    assert math.isclose(context_recall(ctx, ["2Gi", "missing_kw"], "ref"), 0.5, rel_tol=1e-6)

    grounded = "- Increase memory limit to 2Gi for exit code 137 OOMKilled [1]"
    assert faithfulness_score(grounded, ctx, abstained=False, is_answerable=True) == 1.0

    hallucinated = "- Restart the submarine nuclear reactor core immediately [1]"
    assert faithfulness_score(hallucinated, ctx, abstained=False, is_answerable=True) == 0.0


def test_citation_validity_and_abstention() -> None:
    assert citation_validity("Answer [1] and [2].", num_retrieved=3, abstained=False, is_answerable=True) == 1.0
    assert citation_validity("Answer [1] and [9].", num_retrieved=3, abstained=False, is_answerable=True) == 0.5
    assert citation_validity("No citations.", num_retrieved=3, abstained=False, is_answerable=True) == 0.0
    assert citation_validity("Cannot answer.", num_retrieved=3, abstained=True, is_answerable=False) == 1.0
    assert citation_validity("Made up fact [1].", num_retrieved=3, abstained=False, is_answerable=False) == 0.0
