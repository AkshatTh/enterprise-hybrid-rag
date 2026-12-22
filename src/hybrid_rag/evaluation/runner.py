"""Evaluation runner executing ablation experiments and logging runs to MLflow."""

from __future__ import annotations

import asyncio
import json
import logging
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

import mlflow

from hybrid_rag.evaluation.metrics import evaluate_sample
from hybrid_rag.generation.engine import RAGEngine
from hybrid_rag.generation.llm import create_llm_provider
from hybrid_rag.ingestion.pipeline import IngestionPipeline
from hybrid_rag.models import EvalSample, EvalSampleResult, EvalSummary, ExperimentConfig
from hybrid_rag.retrieval.bm25 import BM25Index
from hybrid_rag.retrieval.embeddings import create_embedding_provider
from hybrid_rag.retrieval.reranker import create_reranker
from hybrid_rag.retrieval.retriever import HybridRetriever
from hybrid_rag.retrieval.vector_store import QdrantVectorStore

logger = logging.getLogger(__name__)

_AGG_KEYS = (
    "hit_at_k",
    "recall_at_k",
    "precision_at_k",
    "mrr",
    "ndcg_at_k",
    "context_precision",
    "context_recall",
    "faithfulness",
    "answer_relevancy",
    "citation_validity",
    "latency_ms",
)


def load_golden_dataset(path: str | Path) -> list[EvalSample]:
    """Load and validate a JSON list of `EvalSample` records."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return [EvalSample.model_validate(item) for item in raw]


def _mean(values: list[float]) -> float:
    return round(sum(values) / len(values), 4) if values else 0.0


def _aggregate(results: list[EvalSampleResult]) -> dict[str, float]:
    answerable = [r for r in results if r.is_answerable]
    unanswerable = [r for r in results if not r.is_answerable]
    summary = {k: _mean([getattr(r, k) for r in answerable]) for k in _AGG_KEYS}
    summary["abstention_accuracy"] = (
        round(sum(1.0 for r in unanswerable if r.abstained) / len(unanswerable), 4)
        if unanswerable
        else 1.0
    )
    summary["false_abstention_rate"] = (
        round(sum(1.0 for r in answerable if r.abstained) / len(answerable), 4)
        if answerable
        else 0.0
    )
    return summary


def _aggregate_by_category(results: list[EvalSampleResult]) -> dict[str, dict[str, float]]:
    grouped: dict[str, list[EvalSampleResult]] = defaultdict(list)
    for r in results:
        grouped[r.category].append(r)

    out: dict[str, dict[str, float]] = {}
    for cat, items in sorted(grouped.items()):
        out[cat] = {
            "count": float(len(items)),
            "hit_at_k": _mean([i.hit_at_k for i in items]),
            "recall_at_k": _mean([i.recall_at_k for i in items]),
            "mrr": _mean([i.mrr for i in items]),
            "ndcg_at_k": _mean([i.ndcg_at_k for i in items]),
            "context_precision": _mean([i.context_precision for i in items]),
            "context_recall": _mean([i.context_recall for i in items]),
            "faithfulness": _mean([i.faithfulness for i in items]),
            "answer_relevancy": _mean([i.answer_relevancy for i in items]),
        }
    return out


def run_experiment(
    config: ExperimentConfig,
    corpus_dir: str | Path,
    dataset: list[EvalSample],
    mlflow_tracking_uri: str = "sqlite:///mlflow.db",
    mlflow_experiment_name: str = "enterprise-hybrid-rag",
    artifacts_dir: str | Path = "./artifacts",
    shared_retriever: HybridRetriever | None = None,
    log_to_mlflow: bool = True,
) -> EvalSummary:
    """Execute one evaluation experiment and optionally log params/metrics/artifacts to MLflow."""
    if shared_retriever is not None:
        retriever = shared_retriever
    else:
        embedder = create_embedding_provider(provider=config.embedding_provider, model_name=config.embedding_model)
        store = QdrantVectorStore(mode="memory", collection_name="eval_tmp", vector_dim=embedder.dimension)
        bm25 = BM25Index(index_path=None)
        reranker = create_reranker(provider=config.reranker_provider)
        retriever = HybridRetriever(
            vector_store=store,
            bm25_index=bm25,
            embedding_provider=embedder,
            reranker=reranker,
            top_k_dense=config.top_k_dense,
            top_k_bm25=config.top_k_bm25,
            rrf_k=config.rrf_k,
        )
        pipeline = IngestionPipeline(
            index_target=retriever,
            chunk_strategy=config.chunk_strategy,
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
        )
        asyncio.run(pipeline.ingest_paths([Path(corpus_dir)], reset_index=True))

    llm = create_llm_provider(provider=config.llm_provider)
    engine = RAGEngine(retriever=retriever, llm=llm)

    sample_results: list[EvalSampleResult] = []
    for sample in dataset:
        resp = engine.query(question=sample.question, mode=config.mode, top_k=config.top_k_final)
        sample_results.append(evaluate_sample(sample, resp))

    metrics = _aggregate(sample_results)
    by_category = _aggregate_by_category(sample_results)
    timestamp = datetime.now(UTC).isoformat()

    artifacts_path = Path(artifacts_dir)
    artifacts_path.mkdir(parents=True, exist_ok=True)
    safe_name = config.name.lower().replace(" ", "_").replace("/", "_")
    out_file = artifacts_path / f"eval_{safe_name}.json"

    mlflow_run_id: str | None = None
    if log_to_mlflow:
        mlflow.set_tracking_uri(mlflow_tracking_uri)
        mlflow.set_experiment(mlflow_experiment_name)
        with mlflow.start_run(run_name=config.name) as run:
            mlflow_run_id = run.info.run_id
            mlflow.log_params(config.model_dump())
            mlflow.log_metrics(metrics)
            for cat, cat_metrics in by_category.items():
                for k, v in cat_metrics.items():
                    if k != "count":
                        mlflow.log_metric(f"cat_{cat}_{k}", v)

            summary = EvalSummary(
                run_name=config.name,
                mlflow_run_id=mlflow_run_id,
                timestamp=timestamp,
                config=config,
                num_samples=len(sample_results),
                num_answerable=sum(1 for r in sample_results if r.is_answerable),
                num_unanswerable=sum(1 for r in sample_results if not r.is_answerable),
                metrics=metrics,
                by_category=by_category,
                samples=sample_results,
            )
            out_file.write_text(summary.model_dump_json(indent=2), encoding="utf-8")
            mlflow.log_artifact(str(out_file))
    else:
        summary = EvalSummary(
            run_name=config.name,
            mlflow_run_id=None,
            timestamp=timestamp,
            config=config,
            num_samples=len(sample_results),
            num_answerable=sum(1 for r in sample_results if r.is_answerable),
            num_unanswerable=sum(1 for r in sample_results if not r.is_answerable),
            metrics=metrics,
            by_category=by_category,
            samples=sample_results,
        )
        out_file.write_text(summary.model_dump_json(indent=2), encoding="utf-8")

    return summary


def format_comparison_markdown(summaries: list[EvalSummary]) -> str:
    """Render a clean Markdown benchmark comparison table across experiment runs."""
    headers = [
        "Experiment",
        "Chunking",
        "Mode",
        "Hit@K",
        "Recall@K",
        "MRR",
        "NDCG@K",
        "Ctx Prec",
        "Ctx Recall",
        "Faithful",
        "Ans Rel",
        "Abstain Acc",
        "Latency (ms)",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for s in summaries:
        m = s.metrics
        row = [
            s.run_name,
            s.config.chunk_strategy,
            s.config.mode,
            f"{m.get('hit_at_k', 0.0):.3f}",
            f"{m.get('recall_at_k', 0.0):.3f}",
            f"{m.get('mrr', 0.0):.3f}",
            f"{m.get('ndcg_at_k', 0.0):.3f}",
            f"{m.get('context_precision', 0.0):.3f}",
            f"{m.get('context_recall', 0.0):.3f}",
            f"{m.get('faithfulness', 0.0):.3f}",
            f"{m.get('answer_relevancy', 0.0):.3f}",
            f"{m.get('abstention_accuracy', 0.0):.3f}",
            f"{m.get('latency_ms', 0.0):.1f}",
        ]
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def run_benchmark_suite(
    configs: list[ExperimentConfig],
    corpus_dir: str | Path,
    dataset_path: str | Path,
    mlflow_tracking_uri: str = "sqlite:///mlflow.db",
    mlflow_experiment_name: str = "enterprise-hybrid-rag",
    artifacts_dir: str | Path = "./artifacts",
    log_to_mlflow: bool = True,
) -> list[EvalSummary]:
    """Run multiple ablation configs while reusing indexed corpora for identical ingestion settings."""
    dataset = load_golden_dataset(dataset_path)
    retriever_cache: dict[tuple[str, int, int, str, str, str], HybridRetriever] = {}
    summaries: list[EvalSummary] = []

    for cfg in configs:
        key = (
            cfg.chunk_strategy,
            cfg.chunk_size,
            cfg.chunk_overlap,
            cfg.embedding_provider,
            cfg.embedding_model,
            cfg.reranker_provider,
        )
        if key not in retriever_cache:
            logger.info("Building shared index for key=%s", key)
            embedder = create_embedding_provider(
                provider=cfg.embedding_provider,
                model_name=cfg.embedding_model,
            )
            store = QdrantVectorStore(
                mode="memory",
                collection_name="bench",
                vector_dim=embedder.dimension,
            )
            bm25 = BM25Index(index_path=None)
            reranker = create_reranker(provider=cfg.reranker_provider)
            retriever = HybridRetriever(
                vector_store=store,
                bm25_index=bm25,
                embedding_provider=embedder,
                reranker=reranker,
                top_k_dense=cfg.top_k_dense,
                top_k_bm25=cfg.top_k_bm25,
                rrf_k=cfg.rrf_k,
            )
            pipeline = IngestionPipeline(
                index_target=retriever,
                chunk_strategy=cfg.chunk_strategy,
                chunk_size=cfg.chunk_size,
                chunk_overlap=cfg.chunk_overlap,
            )
            asyncio.run(pipeline.ingest_paths([Path(corpus_dir)], reset_index=True))
            retriever_cache[key] = retriever

        summary = run_experiment(
            config=cfg,
            corpus_dir=corpus_dir,
            dataset=dataset,
            mlflow_tracking_uri=mlflow_tracking_uri,
            mlflow_experiment_name=mlflow_experiment_name,
            artifacts_dir=artifacts_dir,
            shared_retriever=retriever_cache[key],
            log_to_mlflow=log_to_mlflow,
        )
        summaries.append(summary)

    # Save combined report
    out_dir = Path(artifacts_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    md = "# Enterprise Hybrid-RAG Benchmark Report\n\n" + format_comparison_markdown(summaries) + "\n"
    (out_dir / "benchmark_summary.md").write_text(md, encoding="utf-8")
    (out_dir / "benchmark_summary.json").write_text(
        json.dumps([s.model_dump() for s in summaries], indent=2),
        encoding="utf-8",
    )
    return summaries
