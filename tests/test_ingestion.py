"""Unit tests for document parsers and structure-aware chunking."""

from __future__ import annotations

import json
from pathlib import Path

from fpdf import FPDF

from hybrid_rag.ingestion.chunker import chunk_document
from hybrid_rag.ingestion.parsers import discover_files, parse_file_sync


def test_markdown_structure_aware_preserves_tables_and_code(tmp_path: Path) -> None:
    md = tmp_path / "k8s_runbook.md"
    md.write_text(
        """# Kubernetes CrashLoopBackOff Runbook

## Overview
This runbook explains how to diagnose CrashLoopBackOff states in production clusters.

## Severity Matrix

| Code | Exit Signal | Action | SLA |
| :--- | :--- | :--- | :--- |
| 137 | SIGKILL (OOMKilled) | Increase memory limit | 15m |
| 143 | SIGTERM | Graceful shutdown check | 30m |
| 1 | App Exception | Inspect logs | 30m |

## Remediation

Run the following diagnostic commands:

```bash
kubectl describe pod api-server-0 -n prod
kubectl logs api-server-0 -n prod --previous
```

After patching memory limits, verify pod stability for 10 minutes.
""",
        encoding="utf-8",
    )

    doc = parse_file_sync(md)
    assert doc.title == "Kubernetes CrashLoopBackOff Runbook"
    assert doc.doc_type == "runbook"

    chunks = chunk_document(doc, strategy="structure_aware", chunk_size=260, chunk_overlap=40)
    assert len(chunks) >= 3

    table_chunks = [c for c in chunks if c.has_table]
    assert len(table_chunks) == 1
    assert "| 137 | SIGKILL (OOMKilled) |" in table_chunks[0].content
    assert "| 1 | App Exception |" in table_chunks[0].content

    code_chunks = [c for c in chunks if c.has_code]
    assert len(code_chunks) == 1
    assert "kubectl describe pod api-server-0 -n prod" in code_chunks[0].content
    assert "kubectl logs api-server-0 -n prod --previous" in code_chunks[0].content

    # Breadcrumbs injected for context preservation
    assert any("Severity Matrix" in c.section for c in chunks)
    assert any("Remediation" in c.section for c in chunks)


def test_fixed_chunking_baseline(tmp_path: Path) -> None:
    txt = tmp_path / "sample.txt"
    txt.write_text("A" * 600 + " " + "B" * 600, encoding="utf-8")
    doc = parse_file_sync(txt)

    chunks = chunk_document(doc, strategy="fixed", chunk_size=500, chunk_overlap=100)
    assert len(chunks) >= 3
    assert all(c.chunk_strategy == "fixed" for c in chunks)
    assert all(c.char_count <= 500 for c in chunks)


def test_json_ticket_parsing(tmp_path: Path) -> None:
    ticket = tmp_path / "INC-4021.json"
    ticket.write_text(
        json.dumps(
            {
                "ticket_id": "INC-4021",
                "title": "Redis Cache Stampede on Auth Endpoint",
                "severity": "SEV-1",
                "service": "auth-gateway",
                "error_code": "ERR_REDIS_TIMEOUT",
                "root_cause": "Synchronized TTL expiry of 50k session keys.",
                "resolution": "Enabled request coalescing and jittered TTLs.",
                "commands": ["redis-cli --stat", "redis-cli info stats"],
            }
        ),
        encoding="utf-8",
    )

    doc = parse_file_sync(ticket)
    assert doc.doc_type == "incident_ticket"
    assert "INC-4021" in doc.title
    assert "ERR_REDIS_TIMEOUT" in doc.content
    assert "redis-cli --stat" in doc.content


def test_pdf_parsing(tmp_path: Path) -> None:
    pdf_path = tmp_path / "slo_policy.pdf"
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", size=12)
    pdf.multi_cell(
        0,
        8,
        "Enterprise API SLO Policy\nAvailability target is 99.95 percent per rolling 30 days.",
    )
    pdf.output(str(pdf_path))

    doc = parse_file_sync(pdf_path)
    assert doc.doc_type == "pdf_manual"
    assert doc.metadata["page_count"] == 1
    assert "99.95" in doc.content


def test_discover_files_ignores_unsupported(tmp_path: Path) -> None:
    (tmp_path / "a.md").write_text("# A\nhello", encoding="utf-8")
    (tmp_path / "b.json").write_text('{"ticket_id":"1","title":"T"}', encoding="utf-8")
    (tmp_path / "skip.csv").write_text("x,y\n1,2", encoding="utf-8")

    found = discover_files([tmp_path])
    names = [p.name for p in found]
    assert names == ["a.md", "b.json"]
