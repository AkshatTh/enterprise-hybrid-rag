"""Automated RAG evaluation harness with IR/RAGAS-style metrics and MLflow tracking."""

from hybrid_rag.evaluation.metrics import (
    answer_relevancy,
    citation_validity,
    context_precision,
    context_recall,
    evaluate_sample,
    faithfulness_score,
    hit_at_k,
    mrr_score,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)
from hybrid_rag.evaluation.runner import (
    format_comparison_markdown,
    load_golden_dataset,
    run_benchmark_suite,
    run_experiment,
)

__all__ = [
    "answer_relevancy",
    "citation_validity",
    "context_precision",
    "context_recall",
    "evaluate_sample",
    "faithfulness_score",
    "format_comparison_markdown",
    "hit_at_k",
    "load_golden_dataset",
    "mrr_score",
    "ndcg_at_k",
    "precision_at_k",
    "recall_at_k",
    "run_benchmark_suite",
    "run_experiment",
]
