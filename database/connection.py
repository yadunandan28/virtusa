"""
database/connection.py
======================
PURPOSE:
    Creates and manages the PostgreSQL database engine and sessions.
    
    Every module that needs to read/write the database gets a session
    from this file. This centralises connection pool management so
    the entire application shares a single pool of DB connections
    rather than each module opening its own connections.

KEY CONCEPTS:
    Engine:   The connection pool to the database. Created ONCE.
    Session:  A unit of work — like a transaction. Open, do work, close.
              Sessions are short-lived (one per request/operation).
    
    CORRECT:
        with get_db() as session:
            doc = session.get(Document, doc_id)
        # session auto-closed here, connection returned to pool
    
    WRONG:
        session = SessionLocal()  # creates session
        doc = session.get(Document, doc_id)
        # forgot to close → connection leaked → pool exhausted under load

CONNECTION POOL:
    pool_size=10 means up to 10 simultaneous DB connections.
    max_overflow=20 means up to 30 total under peak load.
    After peak, extra connections are closed back to pool_size.
    
    For a banking internal tool with 50-100 concurrent users,
    pool_size=10 with max_overflow=20 is comfortable.
"""

from contextlib import contextmanager
from typing import Generator

from sqlalchemy import create_engine, event, text
from sqlalchemy.orm import Session, sessionmaker

from config.settings import settings
from config.logging_config import get_logger
from models.base import Base

logger = get_logger(__name__)

# ── Engine (created once at module load) ─────────────────────────
engine = create_engine(
    settings.postgres_url,
    pool_size=settings.postgres_pool_size,
    max_overflow=settings.postgres_max_overflow,
    pool_pre_ping=True,    # Checks connection health before use (handles DB restarts)
    echo=False, # Log SQL queries in dev, silent in prod
    connect_args={"sslmode": "require"} 
)

# ── Session Factory ───────────────────────────────────────────────
SessionLocal = sessionmaker(
    bind=engine,
    autocommit=False,   # We manage commits explicitly (safer for banking operations)
    autoflush=False,    # We control when changes are written to DB
    expire_on_commit=False,  # Object attributes stay accessible after commit
)


@contextmanager
def get_db() -> Generator[Session, None, None]:
    """
    Context manager that provides a database session and handles
    commit/rollback/close automatically.
    
    Usage:
        from database.connection import get_db
        from models import Document
        
        with get_db() as db:
            doc = Document(title="Policy v2.1", source_system="sharepoint", ...)
            db.add(doc)
            # commit happens automatically on successful exit
        
        # On exception: rollback happens automatically, then re-raises
    
    This is used by:
    - Phase 2 ingestion workers (saving processed documents)
    - Phase 4 RAG engine (reading documents for citations)
    - Phase 5 audit logger (writing audit log entries)
    """
    session = SessionLocal()
    try:
        yield session
        session.commit()
        logger.debug("db_transaction_committed")
    except Exception as exc:
        session.rollback()
        logger.error("db_transaction_rolled_back", error=str(exc))
        raise
    finally:
        session.close()


def create_all_tables() -> None:
    """
    Creates all database tables defined in models/*.py.
    
    Safe to run multiple times — SQLAlchemy checks if tables exist
    before creating them (checkfirst=True by default).
    
    Run this:
    - On first deployment
    - After adding a new model
    - In test setup
    
    In production, prefer using Alembic migrations (more controlled).
    """
    logger.info("creating_database_tables")
    Base.metadata.create_all(bind=engine)
    logger.info("database_tables_created")


def drop_all_tables() -> None:
    """
    Drops ALL tables. 
    
    WARNING: Destroys all data. 
    Use ONLY in development/testing — never in production.
    """
    if settings.is_production:
        raise RuntimeError("drop_all_tables() is forbidden in production!")
    logger.warning("dropping_all_database_tables")
    Base.metadata.drop_all(bind=engine)


def check_connection() -> bool:
    """
    Tests that the database is reachable.
    Used in application startup health checks.
    
    Returns True if connected, False if not.
    """
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        logger.info("database_connection_ok")
        return True
    except Exception as exc:
        logger.error("database_connection_failed", error=str(exc))
        return False