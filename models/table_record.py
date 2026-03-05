"""
models/table_record.py
======================
PURPOSE:
    Stores structured table data extracted from PDFs, Excel files,
    Confluence pages, or SharePoint documents.

THE CRITICAL DESIGN DECISION — WHY NOT FLATTEN TO TEXT?
    
    Naive approach (what many systems do):
        Table → convert to plain text → embed as a text chunk
        
        "Fee Code | Amount | Currency | Threshold
         FC001    | 25.00  | USD      | <10000
         FC002    | 0.00   | USD      | >10000"
        
        Problem: The LLM receives this as a jumble of text. It cannot
        reliably answer: "What is the fee for a $15,000 transfer?"
        because the table structure (rows, columns, relationships) is lost.
    
    Our approach (correct for enterprise banking):
        Table → store rows in PostgreSQL as structured JSON
             → ALSO generate a natural language summary and embed it
        
        SQL row: { "fee_code": "FC002", "amount": 0.00, "threshold": ">10000" }
        Summary: "Wire transfer fee schedule: no fee (FC002) for amounts
                  over $10,000; $25 fee (FC001) for amounts under $10,000"
        
        This means:
        - Semantic search finds the TABLE via the summary embedding
        - The LLM receives structured data it can reason over accurately
        - SQL queries can directly filter: WHERE row_data->>'fee_code' = 'FC002'

HOW IT WORKS AT QUERY TIME:
    1. User asks: "What is the fee for a $50,000 domestic wire transfer?"
    2. RAG engine searches vector DB → finds table summary embedding
    3. System fetches the actual table rows from PostgreSQL
    4. LLM receives: summary + structured rows → gives accurate answer
"""

import uuid
from typing import TYPE_CHECKING, Optional

from sqlalchemy import Boolean, ForeignKey, Integer, String, Text
from sqlalchemy.dialects.postgresql import ARRAY, JSON, UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from models.base import Base, TimestampMixin, UUIDMixin

if TYPE_CHECKING:
    from models.document import Document


class TableRecord(Base, UUIDMixin, TimestampMixin):
    """
    Stores a table extracted from a document as structured rows.
    
    Table name: table_records
    
    Each TableRecord represents ONE TABLE from a source document.
    The table's rows are stored in the rows_data JSON field.
    """
    __tablename__ = "table_records"

    # ── Parent Document Link ──────────────────────────────────
    document_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("documents.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    document: Mapped["Document"] = relationship(
        "Document", back_populates="table_records"
    )

    # ── Table Metadata ────────────────────────────────────────
    table_index: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        comment="0-based index of this table within its document (first table = 0)"
    )
    page_number: Mapped[Optional[int]] = mapped_column(
        Integer,
        nullable=True,
        comment="Page number where this table appears in the source PDF"
    )
    table_title: Mapped[Optional[str]] = mapped_column(
        Text,
        nullable=True,
        comment="Caption or title above/below the table, if detected"
    )

    # ── Structured Data ───────────────────────────────────────
    column_headers: Mapped[Optional[list]] = mapped_column(
        ARRAY(String),
        nullable=True,
        comment=(
            "List of column header names. "
            "Example: ['Fee Code', 'Amount USD', 'Transfer Type', 'Threshold']"
        )
    )
    rows_data: Mapped[list] = mapped_column(
        JSON,
        nullable=False,
        comment=(
            "All rows stored as a list of dicts. Each dict maps column header → cell value. "
            "Example: [{'Fee Code': 'FC001', 'Amount USD': '25.00', 'Threshold': '<10000'}, ...] "
            "Using JSON (not JSONB) for simplicity; switch to JSONB in production for indexing."
        )
    )
    row_count: Mapped[Optional[int]] = mapped_column(
        Integer,
        nullable=True,
        comment="Number of data rows (excluding header). Useful for quickly assessing table size."
    )
    column_count: Mapped[Optional[int]] = mapped_column(
        Integer,
        nullable=True,
    )

    # ── Natural Language Summary (for semantic search) ────────
    summary: Mapped[Optional[str]] = mapped_column(
        Text,
        nullable=True,
        comment=(
            "LLM-generated plain-English description of what this table contains. "
            "This text is what gets embedded in the vector DB for semantic search. "
            "Example: 'Domestic wire transfer fee schedule showing fee codes, amounts, "
            "and transaction thresholds for retail banking operations.'"
        )
    )
    summary_embedding_id: Mapped[Optional[str]] = mapped_column(
        String(255),
        nullable=True,
        comment="ID of the summary embedding in the vector DB. Links to the semantic search entry."
    )

    # ── Access Control ────────────────────────────────────────
    sensitivity_level: Mapped[str] = mapped_column(
        String(30),
        nullable=False,
        default="Internal",
    )
    allowed_roles: Mapped[list] = mapped_column(
        ARRAY(String),
        nullable=False,
        default=list,
    )
    is_active: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=True,
        index=True,
    )

    def __repr__(self) -> str:
        return (
            f"<TableRecord id={self.id} doc={self.document_id} "
            f"table_index={self.table_index} rows={self.row_count}>"
        )