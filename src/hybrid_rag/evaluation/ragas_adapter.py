"""Optional adapter for LLM-as-a-judge evaluation using RAGAS (`pip install -e ".[ragas]"`).

This module keeps core CI benchmarks 100% deterministic and free, while letting
engineers plug in official RAGAS metrics whenever an OpenAI API key is configured.
"""

from __future__ import annotations

from typing import Any

from hybrid_rag.models import EvalSample, QueryResponse


def run_ragas_evaluation(samples: list[EvalSample], responses: list[QueryResponse]) -> dict[str, Any]:
    """Evaluate `(sample, response)` pairs with RAGAS if installed."""
    try:
        from datasets import Dataset
        from ragas import evaluate
        from ragas.metrics import answer_relevancy, context_precision, context_recall, faithfulness
    except ImportError as exc:
        raise RuntimeError(
            "Optional dependency 'ragas' is not installed. Run: uv pip install -e '.[ragas]'"
        ) from exc

    rows = []
    for sample, resp in zip(samples, responses, strict=True):
        if not sample.is_answerable:
            continue
        rows.append(
            {
                "question": sample.question,
                "answer": resp.answer,
                "contexts": [r.chunk.content for r in resp.retrieved],
                "ground_truth": sample.reference_answer,
            }
        )

    dataset = Dataset.from_list(rows)
    result = evaluate(
        dataset=dataset,
        metrics=[context_precision, context_recall, faithfulness, answer_relevancy],
    )
    return dict(result)
