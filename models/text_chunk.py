"""
models/text_chunk.py
====================
PURPOSE:
    Stores a single semantic chunk of text extracted from a document.
    
    A large document (e.g., a 50-page policy PDF) is split into many
    TextChunk records — each chunk is a meaningful, self-contained
    section of text (a paragraph, a section, a clause).

WHY CHUNK AT ALL?
    LLMs have a context window limit (e.g., 16,000 tokens for GPT-4o).
    You cannot feed an entire 50-page PDF as context. Instead:
    1. Split the document into small chunks (~300–500 tokens each)
    2. Embed each chunk independently
    3. At query time, retrieve only the 3–5 most relevant chunks
    4. Feed just those chunks as context to the LLM

WHY "SEMANTIC" CHUNKING (not fixed-size):
    Fixed-size chunking (every 500 tokens) often splits mid-sentence
    or mid-concept. Semantic chunking detects meaning boundaries:
    - Paragraph breaks
    - Section headers
    - Topic shifts
    This preserves context and improves retrieval accuracy.

EMBEDDING REFERENCE:
    The actual embedding vector (a list of 1536 floats) is NOT stored
    in PostgreSQL. It is stored in the vector database (ChromaDB/Milvus).
    This row stores the chunk_id and metadata; the vector DB stores the
    vector itself. They are linked by the same chunk_id.
    
    PostgreSQL (this model) ←─ chunk_id ─→ Vector DB (ChromaDB/Milvus)
    Stores: text, metadata      Stores: embedding vector, metadata copy
"""

import uuid
from typing import TYPE_CHECKING, Optional

from sqlalchemy import Boolean, ForeignKey, Integer, String, Text
from sqlalchemy.dialects.postgresql import ARRAY, UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from models.base import Base, TimestampMixin, UUIDMixin

if TYPE_CHECKING:
    from models.document import Document


class TextChunk(Base, UUIDMixin, TimestampMixin):
    """
    A single semantic text chunk from a processed document.
    
    Table name: text_chunks
    """
    __tablename__ = "text_chunks"

    # ── Parent Document Link ──────────────────────────────────
    document_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("documents.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
        comment="Links to the parent Document. CASCADE means if doc is deleted, chunks are too."
    )
    document: Mapped["Document"] = relationship(
        "Document", back_populates="text_chunks"
    )

    # ── Chunk Content ─────────────────────────────────────────
    content: Mapped[str] = mapped_column(
        Text,
        nullable=False,
        comment="The actual text of this chunk — what gets embedded and returned to the LLM"
    )
    chunk_index: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        comment="Position of this chunk within its document (0-based). Used for ordering results."
    )
    token_count: Mapped[Optional[int]] = mapped_column(
        Integer,
        nullable=True,
        comment="Approximate token count of this chunk (used to stay within LLM context limits)"
    )

    # ── Source Position ───────────────────────────────────────
    page_number: Mapped[Optional[int]] = mapped_column(
        Integer,
        nullable=True,
        comment="Page number in the source document. Used for citations: 'Source: Policy v2.1, page 7'"
    )
    section_heading: Mapped[Optional[str]] = mapped_column(
        Text,
        nullable=True,
        comment="The heading under which this chunk appears (e.g., '3.2 Wire Transfer Limits')"
    )

    # ── Classification (copied from parent for fast filtering) ─
    # These fields duplicate the parent Document's classification,
    # because every vector DB query needs them for RBAC filtering.
    # Denormalising here avoids expensive JOINs at query time.
    sensitivity_level: Mapped[str] = mapped_column(
        String(30),
        nullable=False,
        comment="Copied from parent Document. Used for RBAC filtering without a JOIN."
    )
    allowed_roles: Mapped[list] = mapped_column(
        ARRAY(String),
        nullable=False,
        comment="Copied from parent Document. The vector DB also stores this for metadata filtering."
    )
    department: Mapped[Optional[str]] = mapped_column(
        String(100),
        nullable=True,
        comment="Copied from parent Document."
    )

    # ── Version Control ───────────────────────────────────────
    is_active: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=True,
        index=True,
        comment="False when the parent document has been superseded. Old chunks kept for audit."
    )

    # ── Embedding Reference ───────────────────────────────────
    embedding_id: Mapped[Optional[str]] = mapped_column(
        String(255),
        nullable=True,
        comment=(
            "The ID of this chunk's embedding in the vector database. "
            "Use this to look up or delete the vector in ChromaDB/Milvus."
        )
    )
    embedding_model: Mapped[Optional[str]] = mapped_column(
        String(100),
        nullable=True,
        comment="Which embedding model was used (e.g., 'text-embedding-3-small'). "
                "If the model changes, old embeddings must be regenerated."
    )

    def __repr__(self) -> str:
        return (
            f"<TextChunk id={self.id} doc={self.document_id} "
            f"index={self.chunk_index} tokens={self.token_count}>"
        )