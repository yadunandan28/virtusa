"""
rag/nodes/classifier_node.py
-----------------------------
Node 2 — ClassifierNode

Responsibilities
----------------
* Determine the query domain from the sanitised query text using fast,
  deterministic keyword matching (no LLM call, no cost).
* Domains: aml | wire_transfer | compliance | hr | general
* Writes: query_domain

Design
------
Each domain has a list of keywords / short phrases. The classifier counts
how many distinct keyword groups match the sanitised query (case-insensitive)
and picks the domain with the highest hit count. Ties are broken by the
ordering of DOMAIN_PRIORITY (most sensitive domain wins). If nothing matches
the default domain is "general".

Keywords deliberately preserve banking acronyms (AML, KYC, SWIFT, IBAN, PEP)
because the BM25 tokeniser in Phase 3 also avoids stemming for this reason.
"""

from __future__ import annotations

import re
import time
from typing import Dict, List, Optional, Tuple

from config.logging_config import get_logger
from rag.state import RAGState

logger = get_logger(__name__)

# ── Domain keyword registry ────────────────────────────────────────────────
# Each entry is a list of (pattern_string, compiled_regex) pairs.
# We use word-boundary anchors so "aml" matches "AML" but not "email".
_RAW_KEYWORDS: Dict[str, List[str]] = {
    "aml": [
        r"\baml\b",
        r"\banti.?money.?launder",
        r"\bkyc\b",
        r"\bknow.?your.?customer",
        r"\bsuspicious.?activity",
        r"\bsar\b",                    # Suspicious Activity Report
        r"\bctr\b",                    # Currency Transaction Report
        r"\bfinancial.?crime",
        r"\bpep\b",                    # Politically Exposed Person
        r"\bsanction",
        r"\bofac\b",
        r"\bbeneficial.?owner",
        r"\bcdd\b",                    # Customer Due Diligence
        r"\bedd\b",                    # Enhanced Due Diligence
        r"\bfatf\b",
        r"\bmoney.?mule",
        r"\bterror.?financ",
        r"\bstruct?ur",                # structuring
        r"\bsmurfi",                   # smurfing
    ],
    "wire_transfer": [
        r"\bwire.?transfer",
        r"\bswift\b",
        r"\biban\b",
        r"\bcorrespondent.?bank",
        r"\bnostro\b",
        r"\bvostro\b",
        r"\bremittance",
        r"\bfx\b",
        r"\bforex\b",
        r"\bforeign.?exchange",
        r"\binternational.?transfer",
        r"\bcross.?border",
        r"\bmt.?103\b",                # SWIFT message type
        r"\bmt.?202\b",
        r"\bsepa\b",
        r"\bachiev",                   # ACH payments
        r"\bfedwire\b",
        r"\bchaps\b",
        r"\btransfer.?limit",
        r"\bpayment.?instruction",
    ],
    "compliance": [
        r"\bcompliance",
        r"\bregulat",
        r"\baudit",
        r"\bpolicy",
        r"\bpolicies",
        r"\bprocedure",
        r"\bsop\b",
        r"\binternal.?control",
        r"\brisk.?assessment",
        r"\bfca\b",                    # UK regulator
        r"\bsec\b",
        r"\bfinra\b",
        r"\bbasel",
        r"\bdodd.?frank",
        r"\bifrs\b",
        r"\bgaap\b",
        r"\bsox\b",                    # Sarbanes-Oxley
        r"\bpci.?dss\b",
        r"\bgdpr\b",
        r"\bdata.?protec",
        r"\bwhistle.?blow",
        r"\bcode.?of.?conduct",
    ],
    "hr": [
        r"\bhuman.?resource",
        r"\b\bhr\b",
        r"\bleave",
        r"\bvacation",
        r"\bannual.?leave",
        r"\bsick.?leave",
        r"\bpayroll",
        r"\bsalar",
        r"\bbenef",
        r"\bonboard",
        r"\boffboard",
        r"\btermination",
        r"\bperformance.?review",
        r"\bpromotion",
        r"\bgrievance",
        r"\bdisciplinar",
        r"\brecruitment",
        r"\bhiring",
        r"\btraining",
        r"\blearning.?develop",
        r"\bwellbeing",
        r"\bremote.?work",
        r"\bwork.?from.?home",
    ],
}

# Domain priority (highest → lowest) for tie-breaking
DOMAIN_PRIORITY: List[str] = ["aml", "wire_transfer", "compliance", "hr", "general"]

# Pre-compile all patterns once at import time
_COMPILED: Dict[str, List[re.Pattern]] = {
    domain: [re.compile(kw, re.IGNORECASE) for kw in keywords]
    for domain, keywords in _RAW_KEYWORDS.items()
}


def _classify(text: str) -> Tuple[str, Dict[str, int]]:
    """
    Return (domain, hit_counts_dict).
    hit_counts maps domain → number of distinct keyword patterns that matched.
    """
    hit_counts: Dict[str, int] = {}
    for domain, patterns in _COMPILED.items():
        count = sum(1 for p in patterns if p.search(text))
        if count:
            hit_counts[domain] = count

    if not hit_counts:
        return "general", {}

    # Pick domain with most hits; break ties using DOMAIN_PRIORITY ordering
    best_domain = max(
        hit_counts.keys(),
        key=lambda d: (hit_counts[d], -DOMAIN_PRIORITY.index(d)),
    )
    return best_domain, hit_counts


def classifier_node(state: RAGState) -> RAGState:
    """LangGraph node — reads sanitised_query, writes query_domain."""
    t0 = time.monotonic()
    query: str = state.get("sanitised_query", state.get("query", ""))
    user_id: str = state.get("user_id", "anonymous")

    log = logger.bind(node="ClassifierNode", user_id=user_id)

    domain, hit_counts = _classify(query)

    elapsed_ms = (time.monotonic() - t0) * 1_000
    log.info(
        "classifier.done",
        domain=domain,
        hit_counts=hit_counts,
        elapsed_ms=round(elapsed_ms, 2),
    )

    return {**state, "query_domain": domain}