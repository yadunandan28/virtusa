"""
database/seeds/seed_roles.py
============================
PURPOSE:
    Populates the database with initial data needed to run the system:
    1. Verifies all role definitions are consistent
    2. Creates test Document records (one per role/sensitivity combination)
    3. Creates test UserSession records for each role (for testing)
    
    Run this ONCE after running 001_initial_schema.sql.
    Safe to re-run — checks for existing records before inserting.

USAGE:
    python database/seeds/seed_roles.py

WHY A SEED SCRIPT:
    Without seed data, every developer who sets up a new environment
    has to manually insert test records. This script automates that,
    ensuring everyone starts with the same consistent baseline.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from datetime import datetime, timezone

from config.logging_config import get_logger
from database.connection import create_all_tables, get_db
from models import Document, UserSession
from rbac.roles import ROLE_DEFINITIONS, RoleName
from rbac.sensitivity import SENSITIVITY_LEVELS

logger = get_logger(__name__)


# ── Sample Documents (one per domain/sensitivity for testing) ──────
SEED_DOCUMENTS = [
    {
        "title": "Standard Wire Transfer Operating Procedure v3.1",
        "source_system": "sharepoint",
        "source_url": "https://sharepoint.bank.internal/ops/wire-transfer-sop",
        "document_type": "sop",
        "department": "Operations",
        "sensitivity_level": "Internal",
        "allowed_roles": [
            RoleName.L1_OPERATIONS,
            RoleName.L2_OPERATIONS,
            RoleName.MANAGEMENT,
            RoleName.ADMIN,
        ],
        "version": "3.1",
        "effective_date": "2024-01-01",
    },
    {
        "title": "AML Transaction Monitoring Thresholds and Indicators — Restricted",
        "source_system": "confluence",
        "source_url": "https://confluence.bank.internal/aml/thresholds",
        "document_type": "policy",
        "department": "AML",
        "sensitivity_level": "Confidential",
        "allowed_roles": [
            RoleName.AML,
            RoleName.COMPLIANCE,
            RoleName.MANAGEMENT,
            RoleName.ADMIN,
        ],
        "version": "2.4",
        "effective_date": "2024-03-01",
    },
    {
        "title": "Compliance Policy Manual — Regulatory Reporting Requirements",
        "source_system": "sharepoint",
        "source_url": "https://sharepoint.bank.internal/compliance/regulatory-reporting",
        "document_type": "regulatory",
        "department": "Compliance",
        "sensitivity_level": "Restricted",
        "allowed_roles": [
            RoleName.COMPLIANCE,
            RoleName.RISK,
            RoleName.L2_OPERATIONS,
            RoleName.MANAGEMENT,
            RoleName.ADMIN,
        ],
        "version": "1.8",
        "effective_date": "2024-02-15",
    },
    {
        "title": "New Employee Onboarding Guide — Operations Team",
        "source_system": "confluence",
        "source_url": "https://confluence.bank.internal/hr/onboarding-ops",
        "document_type": "sop",
        "department": "HR",
        "sensitivity_level": "Internal",
        "allowed_roles": [
            RoleName.L1_OPERATIONS,
            RoleName.L2_OPERATIONS,
            RoleName.HR,
            RoleName.MANAGEMENT,
            RoleName.ADMIN,
        ],
        "version": "4.0",
        "effective_date": "2024-01-15",
    },
    {
        "title": "Risk Framework — Market Risk Appetite Statement Q1 2024",
        "source_system": "sharepoint",
        "source_url": "https://sharepoint.bank.internal/risk/market-risk-appetite",
        "document_type": "risk_framework",
        "department": "Risk",
        "sensitivity_level": "Confidential",
        "allowed_roles": [
            RoleName.RISK,
            RoleName.COMPLIANCE,
            RoleName.MANAGEMENT,
            RoleName.ADMIN,
        ],
        "version": "1.0",
        "effective_date": "2024-01-01",
    },
    {
        "title": "Exception Handling Procedures — Domestic Transfers",
        "source_system": "sharepoint",
        "source_url": "https://sharepoint.bank.internal/ops/exception-procedures",
        "document_type": "exception_rule",
        "department": "Operations",
        "sensitivity_level": "Restricted",
        "allowed_roles": [
            RoleName.L2_OPERATIONS,
            RoleName.COMPLIANCE,
            RoleName.MANAGEMENT,
            RoleName.ADMIN,
        ],
        "version": "2.0",
        "effective_date": "2023-11-01",
    },
]


# ── Test User Sessions (one per role) ─────────────────────────────
SEED_SESSIONS = [
    {
        "user_id": "test-l1-ops-001",
        "user_email": "l1.ops.test@bank.internal",
        "user_display_name": "L1 Ops Test User",
        "user_role": RoleName.L1_OPERATIONS,
        "role_source": "seed_data",
    },
    {
        "user_id": "test-compliance-001",
        "user_email": "compliance.test@bank.internal",
        "user_display_name": "Compliance Test User",
        "user_role": RoleName.COMPLIANCE,
        "role_source": "seed_data",
    },
    {
        "user_id": "test-aml-001",
        "user_email": "aml.test@bank.internal",
        "user_display_name": "AML Test User",
        "user_role": RoleName.AML,
        "role_source": "seed_data",
    },
    {
        "user_id": "test-risk-001",
        "user_email": "risk.test@bank.internal",
        "user_display_name": "Risk Test User",
        "user_role": RoleName.RISK,
        "role_source": "seed_data",
    },
    {
        "user_id": "test-admin-001",
        "user_email": "admin.test@bank.internal",
        "user_display_name": "Admin Test User",
        "user_role": RoleName.ADMIN,
        "role_source": "seed_data",
    },
]


def verify_role_consistency() -> bool:
    """
    Validates that all role definitions are internally consistent.
    Checks that sensitivity levels referenced by roles are valid.
    """
    logger.info("verifying_role_consistency")
    errors = []
    for role_name, role_def in ROLE_DEFINITIONS.items():
        for sensitivity in role_def.allowed_sensitivity:
            if sensitivity not in SENSITIVITY_LEVELS:
                errors.append(
                    f"Role '{role_name}' references unknown sensitivity '{sensitivity}'"
                )
    if errors:
        for error in errors:
            logger.error("role_consistency_error", error=error)
        return False
    logger.info("role_consistency_verified", role_count=len(ROLE_DEFINITIONS))
    return True


def seed_documents(db) -> int:
    """Inserts seed documents. Skips if a document with same title already exists."""
    inserted = 0
    now = datetime.now(timezone.utc).isoformat()

    for doc_data in SEED_DOCUMENTS:
        # Check if already exists
        existing = db.query(Document).filter_by(title=doc_data["title"]).first()
        if existing:
            logger.info("seed_document_already_exists", title=doc_data["title"])
            continue

        doc = Document(
            title=doc_data["title"],
            source_system=doc_data["source_system"],
            source_url=doc_data.get("source_url"),
            document_type=doc_data["document_type"],
            department=doc_data.get("department"),
            sensitivity_level=doc_data["sensitivity_level"],
            allowed_roles=[r.value if hasattr(r, 'value') else r
                           for r in doc_data["allowed_roles"]],
            version=doc_data["version"],
            effective_date=doc_data.get("effective_date"),
            is_active=True,
            ingested_by="seed_script",
        )
        db.add(doc)
        inserted += 1
        logger.info("seed_document_inserted", title=doc_data["title"])

    return inserted


def seed_sessions(db) -> int:
    """Inserts test user sessions for each role. Used in integration tests."""
    inserted = 0
    now = datetime.now(timezone.utc).isoformat()

    for sess_data in SEED_SESSIONS:
        existing = db.query(UserSession).filter_by(
            user_id=sess_data["user_id"]
        ).first()
        if existing:
            logger.info("seed_session_already_exists", user_id=sess_data["user_id"])
            continue

        session = UserSession(
            user_id=sess_data["user_id"],
            user_email=sess_data["user_email"],
            user_display_name=sess_data["user_display_name"],
            user_role=sess_data["user_role"].value if hasattr(
                sess_data["user_role"], 'value') else sess_data["user_role"],
            role_source=sess_data["role_source"],
            is_active=False,    # Test sessions not active by default
            started_at=now,
            expires_at=now,     # Already expired
            chat_history=[],
        )
        db.add(session)
        inserted += 1
        logger.info("seed_session_inserted", user_id=sess_data["user_id"])

    return inserted


def run_seeds() -> None:
    """Main seed runner."""
    logger.info("starting_database_seed")

    # Step 1: Verify roles are consistent
    if not verify_role_consistency():
        logger.error("seed_aborted_role_inconsistency")
        sys.exit(1)

    # Step 2: Ensure tables exist
    create_all_tables()

    # Step 3: Insert seed data
    with get_db() as db:
        docs_inserted = seed_documents(db)
        sessions_inserted = seed_sessions(db)

    logger.info(
        "seed_completed",
        documents_inserted=docs_inserted,
        sessions_inserted=sessions_inserted,
        total_roles=len(ROLE_DEFINITIONS),
    )
    print(f"\n✅ Seed complete: {docs_inserted} documents, {sessions_inserted} sessions inserted.")
    print(f"   Roles defined: {len(ROLE_DEFINITIONS)}")
    print(f"   Sensitivity levels: {list(SENSITIVITY_LEVELS.keys())}")


if __name__ == "__main__":
    run_seeds()