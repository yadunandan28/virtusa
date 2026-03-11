"""
rag/nodes/audit_node.py
------------------------
Node 8 — AuditNode

Responsibilities
----------------
* Write one AuditLog row to PostgreSQL for every query that reaches this node
  (both successful and NO_RESULTS paths — NOT invalid-input or access-denied,
  those are handled in the error branch before retrieval).
* Writes: audit_id (UUID string of the created row)

AuditLog table fields (from models/audit_log.py, Phase 1):
    id, user_id, user_role, query, query_domain,
    doc_ids_retrieved[], response_summary, access_granted, session_id

This node must never raise — a failed audit write is logged as ERROR but the
response is still returned to the user (audit failure != query failure).
"""

from __future__ import annotations

import time
import uuid
from typing import Any, Dict, List, Optional

from config.logging_config import get_logger
from rag.state import RAGState

logger = get_logger(__name__)

_SUMMARY_MAX_CHARS: int = 500  # response_summary is a short excerpt


def _doc_ids_from_chunks(chunks: List[Any]) -> List[str]:
    """Extract document IDs from RankedResult objects for the audit record."""
    ids: List[str] = []
    for chunk in chunks:
        meta = getattr(chunk, "metadata", {}) or {}
        doc_id = meta.get("document_id") or meta.get("doc_id") or ""
        if doc_id and doc_id not in ids:
            ids.append(str(doc_id))
    return ids


def audit_node(state: RAGState) -> RAGState:
    """LangGraph node — writes AuditLog row, writes audit_id to state."""
    t0 = time.monotonic()
    user_id: str = state.get("user_id", "anonymous")
    user_role: str = state.get("user_role", "")
    query: str = state.get("sanitised_query", state.get("query", ""))
    query_domain: Optional[str] = state.get("query_domain", "general")
    session_id: str = state.get("session_id", "")
    chunks: List[Any] = state.get("retrieved_chunks", [])
    cited_response: str = state.get("cited_response", state.get("response", ""))
    error_code: Optional[str] = state.get("error_code")

    log = logger.bind(node="AuditNode", user_id=user_id)

    doc_ids = _doc_ids_from_chunks(chunks)
    response_summary = cited_response[:_SUMMARY_MAX_CHARS]
    access_granted = error_code not in ("ACCESS_DENIED", "INVALID_INPUT")

    # ── Import DB session ──────────────────────────────────────────────────
    try:
        from database.connection import SessionLocal
        from models.audit_log import AuditLog
    except ImportError as exc:
        log.error("audit.import_error", error=str(exc))
        return {**state, "audit_id": None}

    audit_id = str(uuid.uuid4())

    try:
        db = SessionLocal()
        try:
            log_entry = AuditLog(
                id=audit_id,
                user_id=user_id,
                user_role=user_role,
                query=query,
                query_domain=query_domain,
                doc_ids_retrieved=doc_ids,
                response_summary=response_summary,
                access_granted=access_granted,
                session_id=session_id,
            )
            db.add(log_entry)
            db.commit()
        finally:
            db.close()
    except Exception as exc:
        # Never block the response on an audit failure
        log.error("audit.write_error", error=str(exc), audit_id=audit_id)
        return {**state, "audit_id": None}

    elapsed_ms = (time.monotonic() - t0) * 1_000
    log.info(
        "audit.written",
        audit_id=audit_id,
        doc_ids=doc_ids,
        access_granted=access_granted,
        elapsed_ms=round(elapsed_ms, 2),
    )

    return {**state, "audit_id": audit_id}