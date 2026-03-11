"""
rag/nodes/response_node.py
---------------------------
Node 9 — ResponseNode

Responsibilities
----------------
* Assemble the final response dict from all state fields.
* Compute total pipeline response_time_ms from state timing fields.
* Writes: final_response

final_response dict schema
--------------------------
{
    "answer":          str,               # cited_response or error message
    "citations":       List[dict],        # from CitationNode
    "query_domain":    str,
    "response_time_ms": float,            # end-to-end wall-clock time
    "audit_id":        str | None,
    "error":           str | None,
    "error_code":      str | None,
    "success":         bool,
}
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

from config.logging_config import get_logger
from rag.state import RAGState

logger = get_logger(__name__)


def response_node(state: RAGState) -> RAGState:
    """LangGraph node — assembles final_response dict."""
    user_id: str = state.get("user_id", "anonymous")
    log = logger.bind(node="ResponseNode", user_id=user_id)

    error: Optional[str] = state.get("error")
    error_code: Optional[str] = state.get("error_code")
    success: bool = error is None

    # ── Choose answer text ─────────────────────────────────────────────────
    if success:
        answer: str = state.get("cited_response", state.get("response", ""))
    else:
        answer = error or "An unexpected error occurred."

    # ── Compute total response time ────────────────────────────────────────
    retrieval_ms: float = state.get("retrieval_ms", 0.0)
    generation_ms: float = state.get("generation_ms", 0.0)
    # Sum of timed phases (other nodes are sub-millisecond)
    response_time_ms: float = retrieval_ms + generation_ms

    final_response: Dict[str, Any] = {
        "answer": answer,
        "citations": state.get("citations", []),
        "query_domain": state.get("query_domain", "general"),
        "response_time_ms": round(response_time_ms, 2),
        "audit_id": state.get("audit_id"),
        "error": error,
        "error_code": error_code,
        "success": success,
    }

    log.info(
        "response.assembled",
        success=success,
        error_code=error_code,
        response_time_ms=round(response_time_ms, 2),
        n_citations=len(final_response["citations"]),
    )

    return {**state, "final_response": final_response}