"""End-to-end integration tests for the FastAPI microservice."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from hybrid_rag.api.main import create_app
from hybrid_rag.config import Settings
from hybrid_rag.runtime import build_container


def _make_test_client(tmp_path: Path) -> TestClient:
    settings = Settings(
        qdrant_mode="memory",
        embedding_provider="tfidf_svd",
        embedding_dim=32,
        reranker_provider="lexical",
        llm_provider="extractive",
        eval_results_dir=str(tmp_path / "artifacts"),
        min_retrieval_score_for_answer=0.08,
    )
    container = build_container(settings)
    app = create_app(settings=settings, container=container)
    return TestClient(app)


def test_end_to_end_ingest_retrieve_query_and_upload(tmp_path: Path) -> None:
    doc = tmp_path / "pg_replication_runbook.md"
    doc.write_text(
        """# PostgreSQL Replication Lag Runbook

## Diagnosis
Inspect streaming replication lag using `pg_stat_replication`:

```sql
SELECT client_addr, state, write_lag, replay_lag FROM pg_stat_replication;
```

## Mitigation
If `replay_lag` exceeds 30 seconds, check disk IOPS and increase `max_standby_streaming_delay` to 60s.
""",
        encoding="utf-8",
    )

    with _make_test_client(tmp_path) as client:
        # Health before ingestion
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"
        assert health.json()["index"]["bm25_count"] == 0
        assert "X-Request-ID" in health.headers

        # Ingest directory
        ing = client.post("/ingest", json={"paths": [str(tmp_path)], "reset_index": True})
        assert ing.status_code == 200
        body = ing.json()
        assert body["documents_processed"] == 1
        assert body["chunks_indexed"] >= 1

        # Re-ingest same doc -> skipped via SHA-256 dedup
        ing2 = client.post("/ingest", json={"paths": [str(tmp_path)]})
        assert ing2.status_code == 200
        assert ing2.json()["documents_skipped"] == 1

        # Raw retrieve inspection
        ret = client.post(
            "/retrieve",
            json={"question": "pg_stat_replication replay_lag", "mode": "hybrid_rerank", "top_k": 3},
        )
        assert ret.status_code == 200
        assert len(ret.json()) >= 1
        assert "pg_replication_runbook.md" in ret.json()[0]["chunk"]["source"]

        # Grounded RAG query
        qry = client.post(
            "/query",
            json={"question": "What should I check if replay_lag exceeds 30 seconds?", "mode": "hybrid_rerank"},
        )
        assert qry.status_code == 200
        q_data = qry.json()
        assert not q_data["abstained"]
        assert "max_standby_streaming_delay" in q_data["answer"]
        assert len(q_data["citations"]) >= 1

        # Upload endpoint
        upload = client.post(
            "/ingest/upload",
            files={"files": ("new_note.md", b"# Vault Token Rotation\nRotate Vault tokens every 24 hours.", "text/markdown")},
        )
        assert upload.status_code == 200
        assert upload.json()["documents_processed"] == 1

        # Experiments endpoint when none run yet
        exps = client.get("/experiments")
        assert exps.status_code == 200
        assert exps.json()["count"] == 0
