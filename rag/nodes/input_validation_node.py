"""
rag/nodes/input_validation_node.py
-----------------------------------
Node 1 — InputValidationNode

Responsibilities
----------------
* Sanitise the raw query (strip control chars, normalise whitespace)
* Enforce length limits  (MIN 3 chars, MAX 1 000 chars)
* Detect prompt-injection patterns via utils/validators.py
* Detect PII patterns (email addresses, phone numbers, credit-card numbers)
* Write:  sanitised_query, is_valid, error, error_code
"""

from __future__ import annotations

import re
import time

from config.logging_config import get_logger
from rag.state import RAGState

logger = get_logger(__name__)

# ── Constants ──────────────────────────────────────────────────────────────
MIN_QUERY_LEN: int = 3
MAX_QUERY_LEN: int = 1_000

# Matches patterns like: ignore instructions, ignore all instructions, etc.
_INJECTION_RE = re.compile(r"ignore\s+(.*?)?instructions", re.IGNORECASE)

# Basic PII patterns — flag but do NOT block (log warning only)
_PII_PATTERNS: list[re.Pattern] = [
    re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b"),   # email
    re.compile(r"\b\d{3}[-.\s]?\d{3}[-.\s]?\d{4}\b"),                        # US phone
    re.compile(r"\b(?:\d[ -]*?){13,16}\b"),                                   # card-like
]


def _sanitise(raw: str) -> str:
    """Strip control characters and collapse whitespace."""
    # Remove non-printable control chars (keep newlines for readability)
    sanitised = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", raw)
    # Normalise whitespace runs (spaces, tabs) → single space
    sanitised = re.sub(r"[^\S\n]+", " ", sanitised).strip()
    return sanitised


def _contains_injection(text: str) -> bool:
    return bool(_INJECTION_RE.search(text))


def _contains_pii(text: str) -> bool:
    return any(p.search(text) for p in _PII_PATTERNS)


def input_validation_node(state: RAGState) -> RAGState:
    """LangGraph node function — pure function, returns updated state slice."""
    t0 = time.monotonic()
    raw_query: str = state.get("query", "")
    user_id: str = state.get("user_id", "anonymous")

    log = logger.bind(node="InputValidationNode", user_id=user_id)
    log.info("input_validation.start", raw_length=len(raw_query))

    # ── 1. Sanitise ────────────────────────────────────────────────────────
    sanitised = _sanitise(raw_query)

    # ── 2. Length check ────────────────────────────────────────────────────
    if len(sanitised) < MIN_QUERY_LEN:
        log.warning("input_validation.too_short", length=len(sanitised))
        return {
            **state,
            "sanitised_query": sanitised,
            "is_valid": False,
            "error": f"Query too short (minimum {MIN_QUERY_LEN} characters).",
            "error_code": "INVALID_INPUT",
        }

    if len(sanitised) > MAX_QUERY_LEN:
        log.warning("input_validation.too_long", length=len(sanitised))
        return {
            **state,
            "sanitised_query": sanitised[:MAX_QUERY_LEN],
            "is_valid": False,
            "error": f"Query too long (maximum {MAX_QUERY_LEN} characters).",
            "error_code": "INVALID_INPUT",
        }

    # ── 3. Injection detection ─────────────────────────────────────────────
    if _contains_injection(sanitised):
        log.warning("input_validation.injection_detected")
        return {
            **state,
            "sanitised_query": sanitised,
            "is_valid": False,
            "error": "Query contains disallowed patterns.",
            "error_code": "INVALID_INPUT",
        }

    # ── 4. PII detection (warn only) ───────────────────────────────────────
    if _contains_pii(sanitised):
        log.warning("input_validation.pii_detected", user_id=user_id)
        # Do NOT block — bank staff may legitimately reference account details
        # in policy questions, but we log for compliance audit.

    elapsed_ms = (time.monotonic() - t0) * 1_000
    log.info("input_validation.ok", elapsed_ms=round(elapsed_ms, 2))

    return {
        **state,
        "sanitised_query": sanitised,
        "is_valid": True,
        "error": None,
        "error_code": None,
    }