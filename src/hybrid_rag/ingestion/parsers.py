"""Async document parsers for Markdown, plain text, JSON incident tickets, and PDFs."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
from pathlib import Path
from typing import Any

from pypdf import PdfReader

from hybrid_rag.models import Document

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = frozenset({".md", ".markdown", ".txt", ".json", ".pdf"})

_H1_RE = re.compile(r"^#\s+(.+)$", re.MULTILINE)


def sha256_text(text: str) -> str:
    """Compute deterministic SHA-256 hex digest of normalized UTF-8 text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _extract_markdown_title(text: str, fallback: str) -> str:
    match = _H1_RE.search(text)
    if match:
        return match.group(1).strip()
    return fallback.replace("_", " ").replace("-", " ").title()


def _parse_json_ticket(raw: str, source_name: str) -> tuple[str, str, dict[str, Any]]:
    """Convert a structured JSON incident ticket or list of tickets into clean Markdown."""
    data = json.loads(raw)
    tickets = data if isinstance(data, list) else [data]
    sections: list[str] = []
    meta: dict[str, Any] = {"ticket_count": len(tickets)}

    title = source_name
    if len(tickets) == 1 and isinstance(tickets[0], dict):
        t = tickets[0]
        ticket_id = t.get("ticket_id", source_name)
        summary = t.get("title") or t.get("summary") or source_name
        title = f"{ticket_id}: {summary}"
        meta["ticket_id"] = ticket_id
        meta["severity"] = t.get("severity", "unknown")
        meta["service"] = t.get("service", "unknown")

    for ticket in tickets:
        if not isinstance(ticket, dict):
            sections.append(str(ticket))
            continue
        ticket_id = ticket.get("ticket_id", "TICKET")
        t_title = ticket.get("title") or ticket.get("summary") or "Incident"
        lines = [f"# {ticket_id}: {t_title}"]
        for key in ("severity", "service", "status", "error_code", "date", "owner", "root_cause"):
            if key in ticket and ticket[key] is not None:
                lines.append(f"- **{key.replace('_', ' ').title()}**: {ticket[key]}")
        if ticket.get("symptoms"):
            lines.append("\n## Symptoms")
            lines.append(str(ticket["symptoms"]))
        if ticket.get("timeline"):
            lines.append("\n## Timeline")
            timeline = ticket["timeline"]
            if isinstance(timeline, list):
                lines.extend(f"- {entry}" for entry in timeline)
            else:
                lines.append(str(timeline))
        if ticket.get("resolution"):
            lines.append("\n## Resolution")
            lines.append(str(ticket["resolution"]))
        if ticket.get("action_items"):
            lines.append("\n## Action Items")
            items = ticket["action_items"]
            if isinstance(items, list):
                lines.extend(f"- {item}" for item in items)
            else:
                lines.append(str(items))
        if ticket.get("commands"):
            lines.append("\n## Diagnostic Commands\n```bash")
            cmds = ticket["commands"]
            if isinstance(cmds, list):
                lines.extend(str(c) for c in cmds)
            else:
                lines.append(str(cmds))
            lines.append("```")
        sections.append("\n".join(lines))

    return title, "\n\n---\n\n".join(sections), meta


def _parse_pdf_sync(path: Path) -> tuple[str, dict[str, Any]]:
    """Extract text page-by-page from a PDF file using pypdf."""
    reader = PdfReader(str(path))
    pages: list[str] = []
    for idx, page in enumerate(reader.pages, start=1):
        extracted = (page.extract_text() or "").strip()
        if extracted:
            pages.append(f"## Page {idx}\n{extracted}")
    return "\n\n".join(pages), {"page_count": len(reader.pages)}


def parse_file_sync(path: Path, source_label: str | None = None) -> Document:
    """Synchronously parse a single supported file into a `Document`."""
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file extension '{suffix}' for {path}")

    source = source_label or path.name
    metadata: dict[str, Any] = {"extension": suffix, "file_name": path.name}

    if suffix == ".pdf":
        content, pdf_meta = _parse_pdf_sync(path)
        metadata.update(pdf_meta)
        title = path.stem.replace("_", " ").replace("-", " ").title()
        doc_type = "pdf_manual"
    elif suffix == ".json":
        raw = path.read_text(encoding="utf-8")
        title, content, json_meta = _parse_json_ticket(raw, path.stem)
        metadata.update(json_meta)
        doc_type = "incident_ticket"
    elif suffix in {".md", ".markdown"}:
        content = path.read_text(encoding="utf-8")
        title = _extract_markdown_title(content, path.stem)
        doc_type = _infer_doc_type(path.name)
    else:
        content = path.read_text(encoding="utf-8")
        title = path.stem.replace("_", " ").replace("-", " ").title()
        doc_type = "text_doc"

    content = content.replace("\r\n", "\n").strip()
    if not content:
        raise ValueError(f"Document '{source}' contains no extractable text.")

    content_hash = sha256_text(content)
    doc_id = hashlib.sha256(f"{source}:{content_hash}".encode()).hexdigest()[:16]

    return Document(
        doc_id=doc_id,
        source=source,
        title=title,
        doc_type=doc_type,
        content=content,
        content_hash=content_hash,
        metadata=metadata,
    )


def _infer_doc_type(filename: str) -> str:
    lower = filename.lower()
    if "runbook" in lower:
        return "runbook"
    if "adr" in lower or "arch" in lower:
        return "architecture"
    if "policy" in lower or "sla" in lower:
        return "policy"
    if "incident" in lower or "postmortem" in lower:
        return "incident_ticket"
    return "markdown_doc"


async def parse_file(path: Path, source_label: str | None = None) -> Document:
    """Asynchronously parse a single file off the event loop."""
    return await asyncio.to_thread(parse_file_sync, path, source_label)


def discover_files(paths: list[str | Path]) -> list[Path]:
    """Expand files and directories into a sorted list of supported document paths."""
    found: list[Path] = []
    for raw in paths:
        p = Path(raw)
        if not p.exists():
            logger.warning("Ingestion path does not exist: %s", p)
            continue
        if p.is_file():
            if p.suffix.lower() in SUPPORTED_EXTENSIONS:
                found.append(p)
        elif p.is_dir():
            for child in sorted(p.rglob("*")):
                if child.is_file() and child.suffix.lower() in SUPPORTED_EXTENSIONS:
                    found.append(child)
    # Deduplicate preserving order
    seen: set[Path] = set()
    unique: list[Path] = []
    for path in found:
        resolved = path.resolve()
        if resolved not in seen:
            seen.add(resolved)
            unique.append(path)
    return unique


async def parse_files_async(
    paths: list[Path],
    base_dir: Path | None = None,
    concurrency: int = 8,
) -> tuple[list[Document], list[str]]:
    """Parse multiple files concurrently with bounded semaphore concurrency."""
    semaphore = asyncio.Semaphore(concurrency)
    docs: list[Document] = []
    errors: list[str] = []

    async def _worker(path: Path) -> None:
        label = path.name
        if base_dir is not None:
            try:
                label = path.resolve().relative_to(base_dir.resolve()).as_posix()
            except ValueError:
                label = path.name
        async with semaphore:
            try:
                doc = await parse_file(path, source_label=label)
                docs.append(doc)
            except Exception as exc:  # noqa: BLE001
                logger.exception("Failed parsing %s", path)
                errors.append(f"{label}: {exc}")

    await asyncio.gather(*(_worker(p) for p in paths))
    docs.sort(key=lambda d: d.source)
    return docs, errors
