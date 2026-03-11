"""
rag/nodes/citation_node.py
---------------------------
Node 7 — CitationNode

Responsibilities
----------------
* Parse the LLM response for [Source N] references.
* For each referenced source index, build a citation dict from the
  corresponding RankedResult in retrieved_chunks.
* Append a formatted bibliography block to the response text.
* Writes: citations (List[dict]), cited_response (str)

Citation dict schema
--------------------
{
    "index":       int,           # 1-based source number as referenced
    "chunk_id":    str,
    "file_name":   str,
    "page_number": int | None,
    "section":     str,
    "sensitivity": str,
    "score":       float,
}
"""

from __future__ import annotations

import re
import time
from typing import Any, Dict, List, Optional

from config.logging_config import get_logger
from rag.state import RAGState

logger = get_logger(__name__)

# Matches [Source 1], [Source 2], … (case-insensitive, optional whitespace)
_SOURCE_REF_RE = re.compile(r"\[Source\s+(\d+)\]", re.IGNORECASE)


def _extract_referenced_indices(response: str) -> list[int]:
    """Return sorted, deduplicated 1-based source indices found in response."""
    found = {int(m.group(1)) for m in _SOURCE_REF_RE.finditer(response)}
    return sorted(found)


def _chunk_to_citation(index: int, chunk: Any) -> Dict[str, Any]:
    """Build a citation dict from a RankedResult and its 1-based index."""
    meta = getattr(chunk, "metadata", {}) or {}
    return {
        "index": index,
        "chunk_id": getattr(chunk, "chunk_id", ""),
        "file_name": meta.get("file_name", "Unknown"),
        "page_number": meta.get("page_number"),
        "section": meta.get("section_heading", ""),
        "sensitivity": meta.get("sensitivity_level", "Internal"),
        "score": round(float(getattr(chunk, "score", 0.0)), 4),
    }


def _format_bibliography(citations: List[Dict[str, Any]]) -> str:
    """Render a human-readable bibliography block."""
    if not citations:
        return ""

    lines = ["\n\n**Sources:**"]
    for c in citations:
        page_str = f", Page {c['page_number']}" if c["page_number"] else ""
        section_str = f" — {c['section']}" if c["section"] else ""
        lines.append(
            f"[Source {c['index']}] {c['file_name']}{page_str}{section_str} "
            f"[{c['sensitivity']}]"
        )
    return "\n".join(lines)


def citation_node(state: RAGState) -> RAGState:
    """LangGraph node — parses [Source N] refs, builds citations list."""
    t0 = time.monotonic()
    response: str = state.get("response", "")
    chunks: List[Any] = state.get("retrieved_chunks", [])
    user_id: str = state.get("user_id", "anonymous")

    log = logger.bind(node="CitationNode", user_id=user_id)

    # ── Find which source indices the LLM actually cited ───────────────────
    referenced_indices = _extract_referenced_indices(response)
    log.info("citation.refs_found", indices=referenced_indices)

    # ── Build citation dicts for referenced chunks only ────────────────────
    citations: List[Dict[str, Any]] = []
    for idx in referenced_indices:
        chunk_pos = idx - 1  # state chunks are 0-indexed
        if 0 <= chunk_pos < len(chunks):
            citations.append(_chunk_to_citation(idx, chunks[chunk_pos]))
        else:
            log.warning("citation.index_out_of_range", index=idx, n_chunks=len(chunks))

    # ── Build cited_response = response + bibliography ─────────────────────
    bibliography = _format_bibliography(citations)
    cited_response = response + bibliography

    elapsed_ms = (time.monotonic() - t0) * 1_000
    log.info(
        "citation.done",
        n_citations=len(citations),
        elapsed_ms=round(elapsed_ms, 2),
    )

    return {**state, "citations": citations, "cited_response": cited_response}