"""Command-line interface for ingestion, querying, benchmarking, and serving the API."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

import uvicorn

from hybrid_rag.config import get_settings
from hybrid_rag.evaluation.runner import format_comparison_markdown, run_benchmark_suite
from hybrid_rag.logging_utils import configure_logging
from hybrid_rag.models import ExperimentConfig
from hybrid_rag.runtime import build_container


def _default_ablation_configs(embedding_provider: str, embedding_model: str, reranker_provider: str) -> list[ExperimentConfig]:
    """Standard 5-way ablation study proving value of structure-aware chunking, RRF, and reranking."""
    return [
        ExperimentConfig(
            name="fixed_dense_baseline",
            mode="dense",
            chunk_strategy="fixed",
            embedding_provider=embedding_provider,
            embedding_model=embedding_model,
            reranker_provider=reranker_provider,
        ),
        ExperimentConfig(
            name="struct_bm25_only",
            mode="bm25",
            chunk_strategy="structure_aware",
            embedding_provider=embedding_provider,
            embedding_model=embedding_model,
            reranker_provider=reranker_provider,
        ),
        ExperimentConfig(
            name="struct_dense_only",
            mode="dense",
            chunk_strategy="structure_aware",
            embedding_provider=embedding_provider,
            embedding_model=embedding_model,
            reranker_provider=reranker_provider,
        ),
        ExperimentConfig(
            name="struct_hybrid_rrf",
            mode="hybrid",
            chunk_strategy="structure_aware",
            embedding_provider=embedding_provider,
            embedding_model=embedding_model,
            reranker_provider=reranker_provider,
        ),
        ExperimentConfig(
            name="struct_hybrid_rrf_rerank",
            mode="hybrid_rerank",
            chunk_strategy="structure_aware",
            embedding_provider=embedding_provider,
            embedding_model=embedding_model,
            reranker_provider=reranker_provider,
        ),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Enterprise Hybrid-RAG Engine CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="Ingest documents into local Qdrant + BM25 indices")
    p_ingest.add_argument("paths", nargs="+", help="Files or directories to ingest")
    p_ingest.add_argument("--strategy", choices=["structure_aware", "fixed"], default=None)
    p_ingest.add_argument("--reset", action="store_true", help="Reset existing index before ingesting")

    p_query = sub.add_parser("query", help="Ask a question against the indexed knowledge base")
    p_query.add_argument("question", help="Natural language or technical query")
    p_query.add_argument("--mode", choices=["dense", "bm25", "hybrid", "hybrid_rerank"], default="hybrid_rerank")
    p_query.add_argument("--top-k", type=int, default=5)

    p_bench = sub.add_parser("benchmark", help="Run the automated ablation suite and log to MLflow")
    p_bench.add_argument("--corpus", default="data/corpus", help="Corpus directory path")
    p_bench.add_argument("--dataset", default="data/eval/golden_qa.json", help="Golden QA JSON path")
    p_bench.add_argument("--embedding-provider", default="fastembed", choices=["fastembed", "tfidf_svd"])
    p_bench.add_argument("--embedding-model", default="BAAI/bge-small-en-v1.5")
    p_bench.add_argument("--reranker", default="fastembed", choices=["fastembed", "lexical", "none"])
    p_bench.add_argument("--no-mlflow", action="store_true")

    p_serve = sub.add_parser("serve", help="Start the FastAPI microservice")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)

    args = parser.parse_args()
    settings = get_settings()
    configure_logging(level=settings.log_level, json_logs=settings.json_logs)

    if args.command == "ingest":
        container = build_container(settings)
        try:
            res = asyncio.run(
                container.ingestion.ingest_paths(
                    paths=args.paths,
                    chunk_strategy=args.strategy,
                    reset_index=args.reset,
                )
            )
            print(json.dumps(res.model_dump(), indent=2))
        finally:
            container.close()

    elif args.command == "query":
        container = build_container(settings)
        try:
            resp = container.rag_engine.query(args.question, mode=args.mode, top_k=args.top_k)
            print(f"\nAnswer ({resp.mode}, abstained={resp.abstained}):\n{resp.answer}\n")
            if resp.citations:
                print("Citations:")
                for c in resp.citations:
                    print(f"  [{c.index}] {c.source} — {c.section} (score={c.score})")
            print(f"\nLatency: {resp.latency.model_dump()}")
        finally:
            container.close()

    elif args.command == "benchmark":
        configs = _default_ablation_configs(
            embedding_provider=args.embedding_provider,
            embedding_model=args.embedding_model,
            reranker_provider=args.reranker,
        )
        summaries = run_benchmark_suite(
            configs=configs,
            corpus_dir=Path(args.corpus),
            dataset_path=Path(args.dataset),
            mlflow_tracking_uri=settings.mlflow_tracking_uri,
            mlflow_experiment_name=settings.mlflow_experiment_name,
            artifacts_dir=settings.eval_results_dir,
            log_to_mlflow=not args.no_mlflow,
        )
        print("\n" + format_comparison_markdown(summaries))

    elif args.command == "serve":
        uvicorn.run("hybrid_rag.api.main:app", host=args.host, port=args.port, reload=False)


if __name__ == "__main__":
    main()
