"""
rag/state.py
------------
LangGraph state schema for the AI Banking Knowledge Assistant RAG pipeline.
This TypedDict is threaded through all 9 nodes unchanged — each node reads
what it needs and writes its own keys.  No node mutates keys it does not own.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional
from typing_extensions import TypedDict


class RAGState(TypedDict, total=False):
    # ── Input (required, set by caller before graph.invoke()) ──────────────
    query: str
    user_id: str
    user_role: str
    session_id: str

    # ── Node 1 — InputValidationNode ───────────────────────────────────────
    sanitised_query: str          # cleaned / truncated query text
    is_valid: bool                # False  →  graph routes to error exit

    # ── Node 2 — ClassifierNode ────────────────────────────────────────────
    query_domain: Optional[str]   # aml | wire_transfer | compliance | hr | general

    # ── Node 3 — RBACNode ──────────────────────────────────────────────────
    access_context: Optional[Any]  # rbac.access_control.AccessContext instance
    domain_allowed: bool           # False  →  graph routes to error exit
    metadata_filter: Optional[Dict[str, Any]]  # ChromaDB metadata filter dict

    # ── Node 4 — RetrievalNode ─────────────────────────────────────────────
    retrieved_chunks: List[Any]    # List[search.hybrid_search.RankedResult]
    retrieval_ms: float            # wall-clock time for the search call

    # ── Node 5 — ContextBuilderNode ────────────────────────────────────────
    llm_context: str               # formatted context string ≤ 3 000 tokens

    # ── Node 6 — GenerationNode ────────────────────────────────────────────
    response: str                  # raw LLM answer text (after streaming join)
    generation_ms: float

    # ── Node 7 — CitationNode ──────────────────────────────────────────────
    citations: List[Dict[str, Any]]  # [{filename, page, sensitivity, chunk_id}]
    cited_response: str              # response with inline [Source: …] markers

    # ── Node 8 — AuditNode ─────────────────────────────────────────────────
    audit_id: Optional[str]          # UUID of the AuditLog row written

    # ── Node 9 — ResponseNode ──────────────────────────────────────────────
    final_response: Dict[str, Any]   # the dict returned to the caller

    # ── Error channel (set by any node on failure) ─────────────────────────
    error: Optional[str]             # human-readable error message
    error_code: Optional[str]        # INVALID_INPUT | ACCESS_DENIED | NO_RESULTS | LLM_ERROR