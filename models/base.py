"""
models/base.py
==============
PURPOSE:
    Defines the SQLAlchemy DeclarativeBase that every database model
    inherits from. Also defines common columns that EVERY table shares.

WHY A SHARED BASE:
    Without a shared base, you would repeat created_at, updated_at,
    and id on every model. Here we define them once. Every model that
    inherits from Base automatically gets these columns.

WHAT IS SQLAlchemy:
    SQLAlchemy is Python's most popular database toolkit. Instead of
    writing raw SQL, you define Python classes (models) that map to
    database tables. SQLAlchemy translates Python operations into SQL.

    Python:  session.query(Document).filter_by(is_active=True).all()
    SQL:     SELECT * FROM documents WHERE is_active = TRUE;
"""

import uuid
from datetime import datetime, timezone

from sqlalchemy import DateTime, String, func
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    """
    The SQLAlchemy declarative base.
    All models in models/*.py inherit from this class.
    
    By declaring this once and importing it everywhere, SQLAlchemy
    can discover all models and create their tables together via
    Base.metadata.create_all(engine).
    """
    pass


class TimestampMixin:
    """
    Adds created_at and updated_at columns to any model that uses it.
    
    created_at: Set once when the row is first inserted. Never changes.
    updated_at: Automatically updated whenever the row is modified.
    
    These are essential for:
    - Version tracking (when was this chunk last updated?)
    - Audit trails (when was this log entry written?)
    - Compliance (prove the document version in effect on a given date)
    
    Usage:
        class Document(Base, TimestampMixin):
            ...
    """
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),  # DB sets this on INSERT
        nullable=False,
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),        # DB updates this on every UPDATE
        nullable=False,
    )


class UUIDMixin:
    """
    Adds a UUID primary key to any model.
    
    WHY UUID instead of auto-incrementing integers (1, 2, 3...)?
    
    1. UUIDs are globally unique — safe to generate without a DB round-trip
    2. They don't leak information (attacker can't guess "the next document
       ID is 1001 because the last one was 1000")
    3. Safe to use across microservices and distributed systems
    
    Usage:
        class Document(Base, UUIDMixin, TimestampMixin):
            ...
        doc = Document()
        print(doc.id)  # → "3f7e8a2b-1c4d-5e6f-7a8b-9c0d1e2f3a4b"
    """
    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,     # Python generates the UUID before DB insert
        nullable=False,
    )