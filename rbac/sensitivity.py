"""
rbac/sensitivity.py
===================
PURPOSE:
    Defines the data sensitivity classification system used to tag
    every document, chunk, table, image, and email in the knowledge base.

WHY SENSITIVITY LEVELS MATTER:
    Not all documents in a bank carry the same risk if seen by the
    wrong person:
    
    - Public: "Welcome to the bank" onboarding brochure
      → No harm if anyone sees it
    
    - Internal: "Standard wire transfer SOP"
      → Fine for all authenticated employees, not for outsiders
    
    - Restricted: "AML escalation thresholds and indicators"
      → Only the AML and Compliance teams should have this
    
    - Confidential: "Board risk appetite statement Q4 2024"
      → Senior management and named roles only
    
    Getting this wrong can cause regulatory violations, reputational damage,
    or legal liability.

HOW IT WORKS WITH RBAC:
    Every document chunk has BOTH:
    1. sensitivity_level: "Restricted"
    2. allowed_roles: ["AML", "Compliance", "Risk"]
    
    BOTH conditions must be met for retrieval:
    - User's role must be in allowed_roles
    - User's role must have the sensitivity level in its allowed_sensitivity
    
    This double-check prevents edge cases where a role was mistakenly
    added to allowed_roles for a document above their clearance level.
"""

from dataclasses import dataclass
from typing import List


@dataclass
class SensitivityLevel:
    """
    Definition of a single sensitivity classification level.
    
    Fields:
        name:            The classification string stored in the database
        numeric_level:   Hierarchy value (higher = more restricted)
        description:     What this level means
        handling_rules:  How content at this level must be treated
        default_roles:   Roles that CAN access this level by default
                         (individual documents may be more restrictive)
    """
    name: str
    numeric_level: int
    description: str
    handling_rules: List[str]
    default_roles: List[str]


# ── The Four Levels ───────────────────────────────────────────────
SENSITIVITY_LEVELS: dict[str, SensitivityLevel] = {

    "Public": SensitivityLevel(
        name="Public",
        numeric_level=0,
        description=(
            "Non-sensitive information suitable for any audience. "
            "Could be published externally without risk."
        ),
        handling_rules=[
            "No special handling required",
            "May be cached and served without RBAC filter (still require authentication)",
            "Can be referenced in responses to any authenticated user",
        ],
        default_roles=["L1_Operations", "L2_Operations", "Compliance", "Risk",
                       "AML", "HR", "Management", "Admin", "ReadOnly"],
    ),

    "Internal": SensitivityLevel(
        name="Internal",
        numeric_level=1,
        description=(
            "Standard internal business content. Appropriate for all "
            "authenticated employees but should not leave the organisation."
        ),
        handling_rules=[
            "Accessible to all authenticated staff",
            "Must not be shared outside the organisation",
            "Must not be included in responses to unauthenticated requests",
        ],
        default_roles=["L1_Operations", "L2_Operations", "Compliance", "Risk",
                       "AML", "HR", "Management", "Admin", "ReadOnly"],
    ),

    "Restricted": SensitivityLevel(
        name="Restricted",
        numeric_level=2,
        description=(
            "Sensitive content limited to specific teams or roles. "
            "Includes detailed risk thresholds, compliance procedures, "
            "and exception handling rules."
        ),
        handling_rules=[
            "Access limited to explicitly named roles in allowed_roles",
            "L1 Operations staff may NOT access Restricted content",
            "All access logged in audit trail",
            "Must not be exported or copied outside approved systems",
        ],
        default_roles=["L2_Operations", "Compliance", "Risk", "AML", "HR",
                       "Management", "Admin"],
    ),

    "Confidential": SensitivityLevel(
        name="Confidential",
        numeric_level=3,
        description=(
            "Highly sensitive content requiring the strictest access controls. "
            "Includes board decisions, AML investigation details, specific "
            "customer-related policy exceptions, and executive communications."
        ),
        handling_rules=[
            "Access limited to explicitly named individuals or senior roles ONLY",
            "Every access generates a compliance alert for review",
            "Content must never be stored in chat history or exported",
            "Response containing Confidential content must include a watermark warning",
            "Queries involving Confidential content flagged as sensitive_query_flag=True in audit log",
        ],
        default_roles=["Compliance", "AML", "Management", "Admin"],
    ),
}


def get_sensitivity(level_name: str) -> SensitivityLevel:
    """
    Returns a SensitivityLevel by name.
    
    Raises ValueError for unknown levels.
    
    Usage:
        level = get_sensitivity("Restricted")
        print(level.numeric_level)  # → 2
    """
    if level_name not in SENSITIVITY_LEVELS:
        raise ValueError(
            f"Unknown sensitivity level: '{level_name}'. "
            f"Valid levels: {list(SENSITIVITY_LEVELS.keys())}"
        )
    return SENSITIVITY_LEVELS[level_name]


def sensitivity_numeric(level_name: str) -> int:
    """Returns the numeric rank of a sensitivity level (0=Public, 3=Confidential)."""
    return get_sensitivity(level_name).numeric_level


def role_clearance_level(role_name: str) -> int:
    """
    Returns the maximum sensitivity level a role is cleared for.
    
    Derived from rbac/roles.py — the highest sensitivity level
    in the role's allowed_sensitivity list.
    
    Usage:
        role_clearance_level("L1_Operations")  → 1  (Internal)
        role_clearance_level("Compliance")      → 3  (Confidential)
    """
    from rbac.roles import get_role
    role = get_role(role_name)
    if not role.allowed_sensitivity:
        return 0
    return max(sensitivity_numeric(s) for s in role.allowed_sensitivity)


# Flat list of all valid sensitivity level names — used for validation
ALL_SENSITIVITY_LEVELS = ["Public", "Internal", "Restricted", "Confidential"]


def can_access(role_name: str, sensitivity_level: str) -> bool:
    """
    Returns True if a role is cleared to access a given sensitivity level.
    
    Usage:
        can_access("L1_Operations", "Restricted")  → False
        can_access("Compliance",    "Confidential") → True
        can_access("AML",           "Confidential") → True
    """
    role_level = role_clearance_level(role_name)
    doc_level = sensitivity_numeric(sensitivity_level)
    return role_level >= doc_level


# ── Document Type → Default Sensitivity Mapping ───────────────────
# When a new document is ingested, if no sensitivity is explicitly set,
# this mapping provides a sensible default based on document type.
DOCUMENT_TYPE_DEFAULT_SENSITIVITY: dict[str, str] = {
    "policy":           "Internal",
    "sop":              "Internal",
    "product_guide":    "Internal",
    "exception_rule":   "Restricted",
    "regulatory":       "Restricted",
    "aml_procedure":    "Confidential",
    "risk_framework":   "Restricted",
    "email":            "Internal",
    "announcement":     "Internal",
    "board_document":   "Confidential",
    "ticket":           "Internal",
    "hr_policy":        "Restricted",
}


def infer_sensitivity(document_type: str) -> str:
    """
    Suggests a sensitivity level based on document type.
    Used during ingestion when no explicit level is provided.
    
    Always prefer explicitly setting sensitivity. This is a fallback only.
    """
    return DOCUMENT_TYPE_DEFAULT_SENSITIVITY.get(document_type, "Internal")