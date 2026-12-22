"""Structure-aware semantic chunking and fixed-size baseline chunking."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

from hybrid_rag.models import Chunk, ChunkStrategy, Document

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_TABLE_LINE_RE = re.compile(r"^\s*\|.+\|\s*$")


@dataclass
class _Block:
    kind: str  # "heading" | "code" | "table" | "paragraph"
    text: str
    heading_level: int = 0
    heading_text: str = ""


def _parse_blocks(text: str) -> list[_Block]:
    """Segment Markdown/text into atomic blocks keeping tables and code fences intact."""
    lines = text.splitlines()
    blocks: list[_Block] = []
    i = 0
    n = len(lines)

    while i < n:
        line = lines[i]

        # Skip blank lines
        if not line.strip():
            i += 1
            continue

        # Fenced code block (``` or ~~~)
        stripped = line.lstrip()
        if stripped.startswith("```") or stripped.startswith("~~~"):
            fence = stripped[:3]
            code_lines = [line]
            i += 1
            while i < n:
                code_lines.append(lines[i])
                if lines[i].lstrip().startswith(fence):
                    i += 1
                    break
                i += 1
            blocks.append(_Block(kind="code", text="\n".join(code_lines)))
            continue

        # Markdown heading
        h_match = _HEADING_RE.match(line)
        if h_match:
            blocks.append(
                _Block(
                    kind="heading",
                    text=line.strip(),
                    heading_level=len(h_match.group(1)),
                    heading_text=h_match.group(2).strip(),
                )
            )
            i += 1
            continue

        # Markdown table (consecutive pipe lines)
        if _TABLE_LINE_RE.match(line):
            table_lines = [line]
            i += 1
            while i < n and _TABLE_LINE_RE.match(lines[i]):
                table_lines.append(lines[i])
                i += 1
            blocks.append(_Block(kind="table", text="\n".join(table_lines)))
            continue

        # Regular paragraph or list block
        para_lines = [line]
        i += 1
        while i < n:
            nxt = lines[i]
            if not nxt.strip():
                break
            nxt_stripped = nxt.lstrip()
            if (
                nxt_stripped.startswith("```")
                or nxt_stripped.startswith("~~~")
                or _HEADING_RE.match(nxt)
                or _TABLE_LINE_RE.match(nxt)
            ):
                break
            para_lines.append(nxt)
            i += 1
        blocks.append(_Block(kind="paragraph", text="\n".join(para_lines)))

    return blocks


def _make_chunk(
    doc: Document,
    section: str,
    chunk_index: int,
    text: str,
    has_table: bool,
    has_code: bool,
    strategy: ChunkStrategy,
) -> Chunk:
    cleaned = text.strip()
    content_hash = hashlib.sha256(cleaned.encode("utf-8")).hexdigest()[:16]
    chunk_id = hashlib.sha256(f"{doc.doc_id}:{strategy}:{chunk_index}:{content_hash}".encode()).hexdigest()[:20]
    return Chunk(
        chunk_id=chunk_id,
        doc_id=doc.doc_id,
        source=doc.source,
        title=doc.title,
        doc_type=doc.doc_type,
        section=section or "root",
        chunk_index=chunk_index,
        content=cleaned,
        char_count=len(cleaned),
        content_hash=content_hash,
        has_table=has_table,
        has_code=has_code,
        chunk_strategy=strategy,
        metadata={**doc.metadata, "doc_content_hash": doc.content_hash},
    )


def _chunk_structure_aware(doc: Document, chunk_size: int, chunk_overlap: int) -> list[Chunk]:
    """Chunk while tracking heading breadcrumbs and preserving code blocks & tables."""
    blocks = _parse_blocks(doc.content)
    chunks: list[Chunk] = []

    heading_stack: list[tuple[int, str]] = []
    current_parts: list[_Block] = []
    current_len = 0

    def _current_section() -> str:
        if not heading_stack:
            return doc.title
        return " > ".join(text for _, text in heading_stack)

    def _flush(carry_overlap: bool = True) -> None:
        nonlocal current_parts, current_len
        if not current_parts:
            return
        section = _current_section()
        body = "\n\n".join(b.text for b in current_parts)
        contextualized = f"[Document: {doc.title} | Section: {section}]\n{body}"
        has_table = any(b.kind == "table" for b in current_parts)
        has_code = any(b.kind == "code" for b in current_parts)
        chunks.append(
            _make_chunk(
                doc=doc,
                section=section,
                chunk_index=len(chunks),
                text=contextualized,
                has_table=has_table,
                has_code=has_code,
                strategy="structure_aware",
            )
        )

        # Carry trailing narrative paragraph only if it fits overlap budget
        if carry_overlap and chunk_overlap > 0:
            last = current_parts[-1]
            if last.kind == "paragraph" and len(last.text) <= chunk_overlap * 2:
                current_parts = [last]
                current_len = len(last.text)
                return
        current_parts = []
        current_len = 0

    for block in blocks:
        if block.kind == "heading":
            # Flush previous section content before shifting breadcrumb context
            if current_parts and any(b.kind != "heading" for b in current_parts):
                _flush(carry_overlap=False)
            while heading_stack and heading_stack[-1][0] >= block.heading_level:
                heading_stack.pop()
            heading_stack.append((block.heading_level, block.heading_text))
            continue

        block_len = len(block.text)
        # Never split atomic tables or code blocks even if slightly larger than chunk_size
        if block.kind in {"code", "table"}:
            if current_parts and current_len + block_len > chunk_size:
                _flush(carry_overlap=False)
            current_parts.append(block)
            current_len += block_len + 2
            if current_len >= chunk_size:
                _flush(carry_overlap=False)
            continue

        # Handle very long narrative paragraphs by sentence splitting
        if block_len > chunk_size:
            sentences = re.split(r"(?<=[.!?])\s+", block.text)
            for sent in sentences:
                s_len = len(sent)
                if current_parts and current_len + s_len > chunk_size:
                    _flush(carry_overlap=True)
                current_parts.append(_Block(kind="paragraph", text=sent))
                current_len += s_len + 1
            continue

        if current_parts and current_len + block_len > chunk_size:
            _flush(carry_overlap=True)
        current_parts.append(block)
        current_len += block_len + 2

    if current_parts:
        _flush(carry_overlap=False)

    return chunks


def _chunk_fixed(doc: Document, chunk_size: int, chunk_overlap: int) -> list[Chunk]:
    """Naive fixed-size character sliding window baseline (ignores Markdown structure)."""
    text = doc.content
    step = max(1, chunk_size - min(chunk_overlap, chunk_size - 1))
    chunks: list[Chunk] = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        window = text[start:end].strip()
        if window:
            chunks.append(
                _make_chunk(
                    doc=doc,
                    section="fixed_window",
                    chunk_index=len(chunks),
                    text=window,
                    has_table="|" in window and "---" in window,
                    has_code="```" in window,
                    strategy="fixed",
                )
            )
        if end >= len(text):
            break
        start += step
    return chunks


def chunk_document(
    doc: Document,
    strategy: ChunkStrategy = "structure_aware",
    chunk_size: int = 750,
    chunk_overlap: int = 120,
) -> list[Chunk]:
    """Split a `Document` into `Chunk` objects using the chosen strategy."""
    if strategy == "fixed":
        return _chunk_fixed(doc, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return _chunk_structure_aware(doc, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
