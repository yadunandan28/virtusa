"""
models/audit_log.py
===================
PURPOSE:
    Records every user interaction with the chatbot in an immutable,
    append-only audit trail.

WHY THIS IS NON-NEGOTIABLE IN BANKING:
    Banking regulators require that institutions can prove:
    1. What information was given to a staff member
    2. Which document version was used as the source
    3. When exactly the interaction occurred
    4. Who asked the question
    
    If a compliance breach occurs, the audit log answers:
    "Was employee John told about the $10,000 threshold? When? 
     Which policy version was retrieved? Did that version say $10,000
     or the old $8,000 threshold?"
    
    Without this log, the institution cannot defend itself or
    demonstrate that its AI system gave accurate, policy-aligned guidance.

APPEND-ONLY ENFORCEMENT:
    This table MUST be configured at the database level to prevent
    updates and deletes. In PostgreSQL:
    
    CREATE RULE no_update AS ON UPDATE TO audit_logs DO INSTEAD NOTHING;
    CREATE RULE no_delete AS ON DELETE TO audit_logs DO INSTEAD NOTHING;
    
    Additionally, the database user used by the application should
    NOT have UPDATE or DELETE privileges on this table — only INSERT + SELECT.

WHAT GETS LOGGED:
    - Every query (even failed ones)
    - Which documents were retrieved
    - A HASH of the response (not the full text, to save space)
    - Timestamp (millisecond precision)
    - Whether any security events occurred (access denied, sensitive query)

RETENTION:
    Logs must be retained for 7+ years per banking compliance requirements.
    Old logs should be archived to cold storage (e.g., S3 Glacier), not deleted.
"""

import uuid
from typing import Optional

from sqlalchemy import Boolean, Float, String, Text
from sqlalchemy.dialects.postgresql import ARRAY, JSON, UUID
from sqlalchemy.orm import Mapped, mapped_column

from models.base import Base, UUIDMixin

# NOTE: AuditLog intentionally does NOT use TimestampMixin.
# TimestampMixin adds `updated_at` which implies rows can be updated.
# Audit logs are WRITE-ONCE. We use a single logged_at timestamp.


class AuditLog(Base, UUIDMixin):
    """
    Immutable record of a single user interaction.
    
    Table name: audit_logs
    
    IMPORTANT: Configure this table as append-only at DB level.
    Application DB user should have INSERT + SELECT only on this table.
    """
    __tablename__ = "audit_logs"

    # ── Who ───────────────────────────────────────────────────
    user_id: Mapped[str] = mapped_column(
        String(255),
        nullable=False,
        index=True,
        comment="User identifier from the identity provider (Azure AD object ID or LDAP DN)"
    )
    user_role: Mapped[str] = mapped_column(
        String(100),
        nullable=False,
        comment="The role the user had at time of query (roles can change — record the actual role used)"
    )
    session_id: Mapped[str] = mapped_column(
        String(255),
        nullable=False,
        index=True,
        comment="Groups all queries within a single login session"
    )

    # ── When ──────────────────────────────────────────────────
    logged_at: Mapped[str] = mapped_column(
        String(50),
        nullable=False,
        comment="ISO 8601 timestamp with millisecond precision. Example: '2024-03-14T09:30:00.123Z'"
    )

    # ── What Was Asked ────────────────────────────────────────
    query_text: Mapped[str] = mapped_column(
        Text,
        nullable=False,
        comment="The exact query the user submitted"
    )
    query_domain: Mapped[Optional[str]] = mapped_column(
        String(100),
        nullable=True,
        comment="Domain classification result (e.g., 'AML', 'Wire Transfer', 'Onboarding')"
    )
    query_intent: Mapped[Optional[str]] = mapped_column(
        String(100),
        nullable=True,
        comment="Intent classification result (e.g., 'policy_lookup', 'procedure_steps')"
    )

    # ── What Was Retrieved ────────────────────────────────────
    retrieved_doc_ids: Mapped[Optional[list]] = mapped_column(
        ARRAY(UUID(as_uuid=True)),
        nullable=True,
        comment="UUIDs of Document records whose chunks were retrieved and used in the response"
    )
    retrieved_chunk_ids: Mapped[Optional[list]] = mapped_column(
        ARRAY(String),
        nullable=True,
        comment="Vector DB IDs of the specific chunks retrieved (for exact traceability)"
    )
    retrieval_scores: Mapped[Optional[dict]] = mapped_column(
        JSON,
        nullable=True,
        comment="Retrieval scores for each chunk: {chunk_id: score}. Shows confidence of retrieval."
    )

    # ── What Was Answered ─────────────────────────────────────
    response_hash: Mapped[Optional[str]] = mapped_column(
        String(64),
        nullable=True,
        comment=(
            "SHA-256 hash of the response text. "
            "Storing the hash (not full text) allows verification without storing large amounts of data. "
            "If the response is disputed, the original can be compared against the hash."
        )
    )
    response_length_chars: Mapped[Optional[int]] = mapped_column(
        nullable=True,
        comment="Character count of the response (helps detect unexpectedly long/short responses)"
    )
    latency_ms: Mapped[Optional[float]] = mapped_column(
        Float,
        nullable=True,
        comment="Total time from query receipt to response sent, in milliseconds"
    )

    # ── Security Events ───────────────────────────────────────
    access_denied: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=False,
        comment="True if the user attempted to access a document outside their role permissions"
    )
    sensitive_query_flag: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=False,
        comment=(
            "True if the query matched sensitive pattern detection "
            "(e.g., queries about specific account numbers, customer PII, board decisions). "
            "Flagged queries trigger a compliance alert."
        )
    )
    error_occurred: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=False,
        comment="True if any error occurred during processing (retrieval failed, LLM timeout, etc.)"
    )
    error_type: Mapped[Optional[str]] = mapped_column(
        String(100),
        nullable=True,
        comment="Error category if error_occurred=True. Example: 'retrieval_timeout', 'llm_error'"
    )

    def __repr__(self) -> str:
        return (
            f"<AuditLog id={self.id} user={self.user_id} "
            f"role={self.user_role} at={self.logged_at} "
            f"domain={self.query_domain}>"
        )