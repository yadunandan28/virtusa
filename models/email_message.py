"""
models/email_message.py
=======================
PURPOSE:
    Stores emails and internal employee messages/announcements in a
    fully structured format — NOT as plain text blobs.

WHY EMAILS NEED SPECIAL TREATMENT:
    Emails in a banking operations environment often contain:
    - Exception approvals: "Approved: wire transfer FC-2024-009 for $2.5M"
    - Policy announcements: "Effective 1 Jan 2025, the AML threshold changes to..."
    - Escalation threads: critical context for L1 support teams
    - Regulatory circulars forwarded from compliance teams
    
    If we stored emails as plain text, we'd lose:
    - WHO sent it (authority/credibility of the information)
    - WHEN it was sent (crucial for "what policy was active on date X")
    - WHO it was sent TO (role-based access — was this for AML team only?)
    - Whether it was BROADCAST to all staff or targeted to a team
    - The THREAD context (reply chains can reverse decisions)

STRUCTURE vs. TEXT:
    Structured fields (sender, recipients, subject, sent_at, thread_id)
    → stored in PostgreSQL columns for exact filtering
    → "Show me all exception approval emails from compliance@bank.com in March 2024"
    
    Body content → semantically chunked and embedded for RAG retrieval
    → "What did compliance say about AML thresholds last quarter?"

ATTACHMENTS:
    Attachments are NOT stored here. They are extracted and routed to
    the appropriate pipeline:
    - PDF attachment → Document → text_chunks + table_records + image_assets
    - Excel attachment → Document → table_records
    - Word attachment → Document → text_chunks
    The attachment's document_id is stored in attachment_doc_ids.
"""

import uuid
from typing import TYPE_CHECKING, List, Optional

from sqlalchemy import Boolean, String, Text
from sqlalchemy.dialects.postgresql import ARRAY, UUID
from sqlalchemy.orm import Mapped, mapped_column

from models.base import Base, TimestampMixin, UUIDMixin


class EmailMessage(Base, UUIDMixin, TimestampMixin):
    """
    A structured email or internal announcement record.
    
    Table name: email_messages
    
    Note: EmailMessage does NOT link to a Document record directly.
    Instead, it IS a first-class record. Attachments become Documents.
    """
    __tablename__ = "email_messages"

    # ── Identity ──────────────────────────────────────────────
    message_id: Mapped[Optional[str]] = mapped_column(
        String(512),
        nullable=True,
        unique=True,
        comment=(
            "The RFC 2822 Message-ID header from the original email. "
            "Used for deduplication — prevents the same email being ingested twice."
        )
    )
    thread_id: Mapped[Optional[str]] = mapped_column(
        String(512),
        nullable=True,
        index=True,
        comment="Groups all emails in a conversation thread. Same for all replies in a chain."
    )

    # ── Participants ──────────────────────────────────────────
    sender_email: Mapped[str] = mapped_column(
        String(255),
        nullable=False,
        index=True,
        comment="From address. Used to assess authority/source of the information."
    )
    sender_name: Mapped[Optional[str]] = mapped_column(
        String(255),
        nullable=True,
    )
    recipient_emails: Mapped[list] = mapped_column(
        ARRAY(String),
        nullable=False,
        default=list,
        comment="List of To: addresses"
    )
    cc_emails: Mapped[Optional[list]] = mapped_column(
        ARRAY(String),
        nullable=True,
        default=list,
        comment="List of CC: addresses"
    )

    # ── Content ───────────────────────────────────────────────
    subject: Mapped[str] = mapped_column(
        Text,
        nullable=False,
        comment="Email subject line — indexed for keyword search"
    )
    body_plain: Mapped[Optional[str]] = mapped_column(
        Text,
        nullable=True,
        comment="Plain text body of the email (preferred over HTML for chunking)"
    )
    body_html: Mapped[Optional[str]] = mapped_column(
        Text,
        nullable=True,
        comment="Original HTML body (kept for rendering if needed)"
    )
    sent_at: Mapped[Optional[str]] = mapped_column(
        String(50),
        nullable=True,
        comment="ISO 8601 timestamp when the email was sent. Example: '2024-03-14T09:30:00Z'"
    )

    # ── Classification ────────────────────────────────────────
    email_type: Mapped[str] = mapped_column(
        String(50),
        nullable=False,
        default="general",
        comment="Values: policy_announcement | exception_approval | escalation | circular | general"
    )
    is_broadcast: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=False,
        comment=(
            "True for company-wide or team-wide announcements. "
            "False for individual/targeted communications. "
            "Broadcast emails may have broader allowed_roles."
        )
    )
    source_system: Mapped[str] = mapped_column(
        String(50),
        nullable=False,
        default="email",
        comment="Values: email | teams | slack | servicenow_notification"
    )

    # ── Attachments (linked Document IDs) ─────────────────────
    attachment_doc_ids: Mapped[Optional[list]] = mapped_column(
        ARRAY(UUID(as_uuid=True)),
        nullable=True,
        default=list,
        comment=(
            "UUIDs of Document records created from this email's attachments. "
            "Follow these IDs to get the processed content of PDF/Excel attachments."
        )
    )
    attachment_names: Mapped[Optional[list]] = mapped_column(
        ARRAY(String),
        nullable=True,
        default=list,
        comment="Original filenames of attachments (for display in citations)"
    )

    # ── Chunking Reference ────────────────────────────────────
    chunk_ids: Mapped[Optional[list]] = mapped_column(
        ARRAY(String),
        nullable=True,
        default=list,
        comment=(
            "IDs of text chunks created from this email body in the vector DB. "
            "Long emails are split into multiple chunks by reply boundary."
        )
    )

    # ── Access Control ────────────────────────────────────────
    sensitivity_level: Mapped[str] = mapped_column(
        String(30),
        nullable=False,
        default="Internal",
        comment="Data classification: Public | Internal | Restricted | Confidential"
    )
    allowed_roles: Mapped[list] = mapped_column(
        ARRAY(String),
        nullable=False,
        default=list,
        comment=(
            "Roles that can access this email. For targeted emails (is_broadcast=False), "
            "this should match the recipient's team role. "
            "For broadcasts, this may include all roles."
        )
    )
    target_roles: Mapped[Optional[list]] = mapped_column(
        ARRAY(String),
        nullable=True,
        comment=(
            "Intended audience roles (derived from recipients or explicit tagging). "
            "Example: ['AML', 'Compliance'] for an AML team circular. "
            "Useful for domain routing even if allowed_roles is broader."
        )
    )
    is_active: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=True,
        index=True,
    )

    def __repr__(self) -> str:
        return (
            f"<EmailMessage id={self.id} from={self.sender_email} "
            f"subject='{self.subject[:40]}' sent={self.sent_at}>"
        )