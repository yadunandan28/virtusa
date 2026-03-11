"""
rag/nodes/context_builder_node.py
-----------------------------------
Node 5 — ContextBuilderNode

Responsibilities
----------------
* Format the List[RankedResult] from RetrievalNode into a single string that
  fits inside the LLM context window.
* Each chunk is rendered as a numbered source block with metadata header so
  the GenerationNode and CitationNode can reference it unambiguously.
* Token budget: MAX_CONTEXT_TOKENS ≈ 3 000 tokens  (≈ 12 000 chars at 4
  chars/token — conservative to leave room for system prompt + query + reply).
* Writes: llm_context
"""

from __future__ import annotations

import time
from typing import Any, List

from config.logging_config import get_logger
from rag.state import RAGState

logger = get_logger(__name__)

# ── Constants ──────────────────────────────────────────────────────────────
MAX_CONTEXT_CHARS: int = 12_000   # ~3 000 tokens at 4 chars/token
CHARS_PER_TOKEN: float = 4.0      # rough estimate used for budgeting only

# Separator used between source blocks (also appears in CitationNode parsing)
_BLOCK_SEP = "\n" + "─" * 60 + "\n"


def _format_chunk(index: int, chunk: Any) -> str:
    """
    Render a single RankedResult into a labelled source block.

    Expected RankedResult attributes (from Phase 3 search/reranker.py):
        chunk_id, content, score, metadata dict with keys:
        file_name, page_number, section_heading, sensitivity_level,
        document_type, allowed_roles
    """
    meta = getattr(chunk, "metadata", {}) or {}

    file_name: str = meta.get("file_name", "Unknown document")
    page: Any = meta.get("page_number", "—")
    section: str = meta.get("section_heading", "")
    sensitivity: str = meta.get("sensitivity_level", "Internal")
    doc_type: str = meta.get("document_type", "")
    score: float = getattr(chunk, "score", 0.0)
    content: str = getattr(chunk, "content", "")

    header_parts = [f"[Source {index}]", file_name]
    if page and page != "—":
        header_parts.append(f"Page {page}")
    if section:
        header_parts.append(f"§ {section}")
    if doc_type:
        header_parts.append(doc_type)
    header_parts.append(f"[{sensitivity}]")

    header = "  |  ".join(header_parts)
    return f"{header}\n{content.strip()}"


def context_builder_node(state: RAGState) -> RAGState:
    """LangGraph node — formats retrieved chunks into llm_context string."""
    t0 = time.monotonic()
    chunks: List[Any] = state.get("retrieved_chunks", [])
    user_id: str = state.get("user_id", "anonymous")

    log = logger.bind(node="ContextBuilderNode", user_id=user_id)
    log.info("context_builder.start", n_chunks=len(chunks))

    blocks: List[str] = []
    total_chars: int = 0
    included: int = 0

    for i, chunk in enumerate(chunks, start=1):
        block = _format_chunk(i, chunk)
        block_chars = len(block)

        if total_chars + block_chars > MAX_CONTEXT_CHARS:
            log.warning(
                "context_builder.truncated",
                included=included,
                skipped=len(chunks) - included,
                budget_chars=MAX_CONTEXT_CHARS,
            )
            break

        blocks.append(block)
        total_chars += block_chars
        included += 1

    llm_context = _BLOCK_SEP.join(blocks) if blocks else ""

    elapsed_ms = (time.monotonic() - t0) * 1_000
    log.info(
        "context_builder.done",
        included_chunks=included,
        total_chars=total_chars,
        elapsed_ms=round(elapsed_ms, 2),
    )

    return {**state, "llm_context": llm_context}