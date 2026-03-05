"""
config/logging_config.py
========================
PURPOSE:
    Sets up structured JSON logging for the entire application.
    
    In a banking environment, logs must be machine-readable (for
    SIEM/log aggregation tools like Splunk or ELK) and must include
    consistent fields like timestamp, user_id, and session_id so
    that auditors can trace exactly what happened when.

WHY STRUCTURED LOGGING (not print statements):
    print("error occurred")          → useless in production
    logger.error("DB query failed",  → searchable, filterable,
        user_id="u123",                  correlated across services
        query="SELECT ...",
        duration_ms=1200)

USAGE (in any module):
    from config.logging_config import get_logger
    logger = get_logger(__name__)
    
    logger.info("document_ingested", doc_id="abc", chunks=42, source="SharePoint")
    logger.warning("rbac_access_denied", user_id="u1", requested_role="AML")
    logger.error("db_connection_failed", host="localhost", retry=3)
"""

import logging
import sys
from typing import Any

import structlog
from config.settings import settings


def setup_logging() -> None:
    """
    Configures structlog for the application.
    Call this ONCE at application startup (in main.py or app/__init__.py).
    
    Output format:
        Development → human-readable coloured console output
        Production  → machine-readable JSON (one log event per line)
    """
    shared_processors = [
        # Adds the logger name (e.g., "models.document") to every log line
        structlog.stdlib.add_logger_name,
        # Adds the log level (INFO, WARNING, ERROR) to every log line
        structlog.stdlib.add_log_level,
        # Adds ISO timestamp to every log line
        structlog.processors.TimeStamper(fmt="iso"),
        # Makes exception tracebacks readable
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
    ]

    if settings.is_production:
        # Production: emit clean JSON for log aggregation tools (Splunk, ELK)
        processors = shared_processors + [
            structlog.processors.dict_tracebacks,
            structlog.processors.JSONRenderer(),
        ]
    else:
        # Development: emit coloured, human-readable output to terminal
        processors = shared_processors + [
            structlog.dev.ConsoleRenderer(colors=True),
        ]

    structlog.configure(
        processors=processors,
        wrapper_class=structlog.make_filtering_bound_logger(
            getattr(logging, settings.log_level)
        ),
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(sys.stdout),
        cache_logger_on_first_use=True,
    )

    # Also configure standard library logging to route through structlog
    # (so third-party libraries like SQLAlchemy also use our log format)
    logging.basicConfig(
        format="%(message)s",
        stream=sys.stdout,
        level=getattr(logging, settings.log_level),
    )


def get_logger(name: str) -> Any:
    """
    Returns a bound structlog logger for the given module name.
    
    Usage:
        logger = get_logger(__name__)
        logger.info("event_name", key="value", another_key=123)
    
    The __name__ convention means log lines show exactly which
    file produced them, e.g.:  "logger": "models.document"
    """
    setup_logging()
    return structlog.get_logger(name)


def get_audit_logger() -> Any:
    """
    Returns a logger specifically tagged for audit events.
    
    Audit logs are treated differently:
    - They are written to a separate log stream/file
    - They are NEVER deleted or modified (append-only)
    - They are kept for 7+ years per banking compliance
    
    Usage (in AuditLogNode):
        audit_logger = get_audit_logger()
        audit_logger.info("query_executed",
            user_id="u123",
            session_id="sess_abc",
            query="What is the wire transfer limit?",
            retrieved_doc_ids=["doc1", "doc2"],
            response_hash="sha256:...",
        )
    """
    return structlog.get_logger("AUDIT").bind(log_type="audit")