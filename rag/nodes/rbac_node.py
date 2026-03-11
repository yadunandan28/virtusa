"""
rag/nodes/rbac_node.py
-----------------------
Node 3 — RBACNode

Responsibilities
----------------
* Build an AccessContext for the current user via
  access_controller.build_access_context(user_id, user_role).
* Check whether the detected query_domain is permitted for this role using
  rbac.roles.role_can_access_domain().
* Build the ChromaDB metadata_filter dict for downstream vector search.
* Writes: access_context, domain_allowed, metadata_filter, error, error_code

Raises no exceptions — all failures are encoded as error state so the graph
can route to a graceful error response.
"""

from __future__ import annotations

import json
import time
from typing import Any, Dict, List, Optional

from config.logging_config import get_logger
from rag.state import RAGState

logger = get_logger(__name__)


def _build_metadata_filter(access_context: Any) -> Dict[str, Any]:
    """
    Build the ChromaDB $and filter from an AccessContext.

    Phase 3 stores allowed_roles in ChromaDB as a JSON string, e.g.
    '["AML","Admin"]', so we use $contains to check membership.

    The filter structure matches the pattern established in
    search/vector_store.py (3-layer RBAC filter):
      1. allowed_roles $contains the user's role
      2. sensitivity_level $in the role's allowed sensitivity levels
      3. is_active $eq True
    """
    allowed_sensitivities: List[str] = list(access_context.allowed_sensitivity_levels)

    return {
        "$and": [
            {"allowed_roles": {"$contains": access_context.user_role}},
            {"sensitivity_level": {"$in": allowed_sensitivities}},
            {"is_active": {"$eq": True}},
        ]
    }


def rbac_node(state: RAGState) -> RAGState:
    """LangGraph node — reads user_id, user_role, query_domain; writes RBAC state."""
    t0 = time.monotonic()
    user_id: str = state.get("user_id", "anonymous")
    user_role: str = state.get("user_role", "")
    query_domain: Optional[str] = state.get("query_domain", "general")

    log = logger.bind(node="RBACNode", user_id=user_id, role=user_role)
    log.info("rbac.start", domain=query_domain)

    # ── Import singletons (lazy to avoid circular imports at module level) ──
    try:
        from rbac.access_control import access_controller
        from rbac.roles import role_can_access_domain
    except ImportError as exc:
        log.error("rbac.import_error", error=str(exc))
        return {
            **state,
            "access_context": None,
            "domain_allowed": False,
            "metadata_filter": None,
            "error": "RBAC subsystem unavailable.",
            "error_code": "ACCESS_DENIED",
        }

    # ── Build AccessContext ─────────────────────────────────────────────────
    try:
        access_context = access_controller.build_access_context(
            user_id=user_id,
            user_role=user_role,
        )
    except Exception as exc:
        log.error("rbac.build_context_error", error=str(exc))
        return {
            **state,
            "access_context": None,
            "domain_allowed": False,
            "metadata_filter": None,
            "error": "Failed to build access context.",
            "error_code": "ACCESS_DENIED",
        }

    # ── Domain gate ────────────────────────────────────────────────────────
    allowed: bool = role_can_access_domain(user_role, query_domain or "general")

    if not allowed:
        log.warning(
            "rbac.domain_denied",
            domain=query_domain,
            role=user_role,
        )
        return {
            **state,
            "access_context": access_context,
            "domain_allowed": False,
            "metadata_filter": None,
            "error": (
                f"Your role '{user_role}' does not have access to the "
                f"'{query_domain}' knowledge domain."
            ),
            "error_code": "ACCESS_DENIED",
        }

    # ── Build ChromaDB metadata filter ─────────────────────────────────────
    metadata_filter = _build_metadata_filter(access_context)

    elapsed_ms = (time.monotonic() - t0) * 1_000
    log.info(
        "rbac.ok",
        domain=query_domain,
        sensitivities=list(access_context.allowed_sensitivity_levels),
        elapsed_ms=round(elapsed_ms, 2),
    )

    return {
        **state,
        "access_context": access_context,
        "domain_allowed": True,
        "metadata_filter": metadata_filter,
        "error": None,
        "error_code": None,
    }