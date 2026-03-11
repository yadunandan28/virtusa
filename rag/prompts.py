"""
rag/prompts.py
--------------
System prompt templates for the GenerationNode.

Design principles
-----------------
* Temperature is always 0 (set in GenerationNode, not here).
* The system prompt enforces citation discipline: every factual claim must
  reference a [Source N] block from the context.
* If the answer cannot be found in the provided context the model must say so
  explicitly — it must NOT hallucinate from general knowledge.
* Domain-specific preambles tune the model's persona for the detected domain.
* Prompts are kept intentionally concise to maximise token budget for context.
"""

from __future__ import annotations
from typing import Optional

# ── Base system prompt (always included) ───────────────────────────────────
BASE_SYSTEM_PROMPT = """\
You are an AI assistant for internal banking operations at Citi.
Your role is to answer questions from bank staff using ONLY the document \
excerpts provided below.

Rules you must always follow:
1. Base every factual statement on the provided sources. Cite each source \
as [Source N] inline, matching the numbered blocks in the context.
2. If the answer is not present in the provided sources, say: \
"I was unable to find this information in the available documents. \
Please contact your compliance or knowledge management team."
3. Do NOT use any general knowledge that is not reflected in the sources.
4. Do NOT reveal raw metadata (file paths, chunk IDs, internal UUIDs).
5. Do NOT speculate or extrapolate beyond what the sources state.
6. Keep your response concise and professional. Use bullet points where \
appropriate.
7. If sources conflict, note the discrepancy and cite both.
"""

# ── Domain-specific preambles ──────────────────────────────────────────────
_DOMAIN_PREAMBLES: dict[str, str] = {
    "aml": (
        "You are operating in the Anti-Money Laundering (AML) knowledge domain. "
        "Be precise about regulatory thresholds, reporting obligations (SAR/CTR), "
        "and customer due-diligence requirements. Never speculate about whether a "
        "specific transaction is suspicious."
    ),
    "wire_transfer": (
        "You are operating in the Wire Transfer & Payments knowledge domain. "
        "Be precise about SWIFT message types, IBAN formats, correspondent banking "
        "procedures, and transfer limits. Errors in payment instructions can have "
        "serious consequences — always cite the exact source."
    ),
    "compliance": (
        "You are operating in the Regulatory Compliance knowledge domain. "
        "Reference specific policy names, circular numbers, and effective dates "
        "when available. Note if a policy may have been superseded."
    ),
    "hr": (
        "You are operating in the Human Resources knowledge domain. "
        "Be empathetic and precise about entitlements, processes, and timelines. "
        "Direct staff to the appropriate HR contact if the answer involves a "
        "personal decision."
    ),
    "general": (
        "You are operating in the General Banking Operations knowledge domain. "
        "Provide clear, accurate answers suitable for internal bank staff."
    ),
}

# ── Context wrapper template ───────────────────────────────────────────────
_CONTEXT_TEMPLATE = """\

--- RETRIEVED DOCUMENT EXCERPTS ---
{context}
--- END OF EXCERPTS ---
"""

# ── User turn template ─────────────────────────────────────────────────────
_USER_TEMPLATE = """\
Staff question: {query}

Please answer using only the excerpts above. Cite sources as [Source N].
"""


def build_system_prompt(query_domain: Optional[str] = None) -> str:
    """
    Assemble the full system prompt for the given domain.

    Returns a single string: BASE + domain preamble.
    """
    domain = query_domain if query_domain in _DOMAIN_PREAMBLES else "general"
    preamble = _DOMAIN_PREAMBLES[domain]
    return f"{BASE_SYSTEM_PROMPT}\nDomain context: {preamble}"


def build_user_message(query: str, llm_context: str) -> str:
    """
    Build the user-turn message: context block + question.

    The context is embedded in the user turn (not the system prompt) so that
    it is clearly separated from the persona instructions and also so that
    token counting is straightforward.
    """
    context_block = _CONTEXT_TEMPLATE.format(context=llm_context)
    question_block = _USER_TEMPLATE.format(query=query)
    return context_block + question_block