"""
models/document.py
==================
PURPOSE:
    Represents a single source document ingested into the system.
    This is the PARENT record. Every text chunk, table, image, and
    email body chunk links back to one Document record.

ANALOGY:
    Think of Document as the "folder" and TextChunk/TableRecord/
    ImageAsset as the "files inside it". When you ingest a PDF,
    you create ONE Document row, then many child records.

WHAT IT STORES:
    - Where the document came from (SharePoint, Confluence, PDF, etc.)
    - Which department owns it
    - Which version it is
    - Whether it is the current active version
    - Who is allowed to access it (RBAC)
    - When it was last updated

VERSION CONTROL DESIGN:
    When a document is re-ingested (updated source):
    1. The OLD Document row is marked  is_active=False
    2. A NEW Document row is inserted  is_active=True
    3. The new row's supersedes_id points to the old row
    
    This means we NEVER delete old versions — critical for compliance audits.
    "Show me what policy was in effect on 14 March 2024" is always answerable.
"""

import uuid
from typing import TYPE_CHECKING, List, Optional

from sqlalchemy import Boolean, String, Text
from sqlalchemy.dialects.postgresql import ARRAY, UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from models.base import Base, TimestampMixin, UUIDMixin

if TYPE_CHECKING:
    # TYPE_CHECKING block avoids circular imports at runtime.
    # These imports are only used by type checkers (mypy, IDE autocomplete).
    from models.text_chunk import TextChunk
    from models.table_record import TableRecord
    from models.image_asset import ImageAsset


class Document(Base, UUIDMixin, TimestampMixin):
    """
    Parent record for every ingested document.
    
    Table name: documents
    """
    __tablename__ = "documents"

    # ── Source Information ────────────────────────────────────
    source_system: Mapped[str] = mapped_column(
        String(50),
        nullable=False,
        comment="Where this document came from. Values: sharepoint | confluence | jira | email | pdf | servicenow | network_drive"
    )
    source_url: Mapped[Optional[str]] = mapped_column(
        Text,
        nullable=True,
        comment="Direct URL or file path to the original document (for citations)"
    )
    source_doc_id: Mapped[Optional[str]] = mapped_column(
        String(255),
        nullable=True,
        comment="The document's ID in the source system (e.g., SharePoint item ID, Confluence page ID)"
    )
    title: Mapped[str] = mapped_column(
        Text,
        nullable=False,
        comment="Human-readable document title shown in citations"
    )

    # ── Ownership & Classification ────────────────────────────
    department: Mapped[Optional[str]] = mapped_column(
        String(100),
        nullable=True,
        comment="Owning department. Examples: Operations, Compliance, Risk, AML, HR"
    )
    document_type: Mapped[str] = mapped_column(
        String(50),
        nullable=False,
        comment="Category: policy | sop | product_guide | exception_rule | email | ticket | regulatory"
    )
    sensitivity_level: Mapped[str] = mapped_column(
        String(30),
        nullable=False,
        default="Internal",
        comment="Data classification. Values: Public | Internal | Restricted | Confidential"
    )
    allowed_roles: Mapped[List[str]] = mapped_column(
        ARRAY(String),
        nullable=False,
        default=list,
        comment=(
            "List of roles that may access this document. "
            "Enforced at query time in rbac/access_control.py. "
            "Example: ['L1_Operations', 'Compliance', 'Risk']"
        )
    )

    # ── Version Control ───────────────────────────────────────
    version: Mapped[str] = mapped_column(
        String(20),
        nullable=False,
        default="1.0",
        comment="Document version string. Examples: '1.0', '2.3', '2024-Q1'"
    )
    effective_date: Mapped[Optional[str]] = mapped_column(
        String(20),
        nullable=True,
        comment="Date this version came into effect (for policy documents). Format: YYYY-MM-DD"
    )
    is_active: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=True,
        index=True,      # Index this column — nearly every query filters by it
        comment="False when a newer version exists. Old versions kept for audit trail."
    )
    supersedes_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True),
        nullable=True,
        comment="UUID of the Document record this version replaces. None for first version."
    )

    # ── Ingestion Tracking ────────────────────────────────────
    ingested_by: Mapped[Optional[str]] = mapped_column(
        String(100),
        nullable=True,
        comment="Service account or worker that ingested this document"
    )
    content_hash: Mapped[Optional[str]] = mapped_column(
        String(64),
        nullable=True,
        comment=(
            "SHA-256 hash of the raw document content. "
            "Used to detect if a document has actually changed before re-ingesting."
        )
    )
    page_count: Mapped[Optional[int]] = mapped_column(
        nullable=True,
        comment="Number of pages (PDFs) or sections (Confluence pages)"
    )

    # ── Relationships ─────────────────────────────────────────
    # These tell SQLAlchemy how this table relates to others.
    # "lazy='select'" means child records are loaded only when accessed.
    text_chunks: Mapped[List["TextChunk"]] = relationship(
        "TextChunk", back_populates="document", lazy="select"
    )
    table_records: Mapped[List["TableRecord"]] = relationship(
        "TableRecord", back_populates="document", lazy="select"
    )
    image_assets: Mapped[List["ImageAsset"]] = relationship(
        "ImageAsset", back_populates="document", lazy="select"
    )

    def __repr__(self) -> str:
        return (
            f"<Document id={self.id} title='{self.title[:40]}' "
            f"source={self.source_system} version={self.version} active={self.is_active}>"
        )