"""
rbac/roles.py
=============
PURPOSE:
    Defines every role in the system, what each role is allowed to
    access, and which knowledge domains they can query.

THIS IS THE SINGLE SOURCE OF TRUTH FOR ROLES.
    When you add a new role or change permissions, you change it HERE.
    The rest of the system (access_control.py, seed_roles.py, tests)
    all reference these definitions.

HOW ROLES WORK IN THE SYSTEM:
    1. User logs in → identity provider (Azure AD/LDAP) returns their group
    2. Their group maps to one of these Role names
    3. The role is stored in UserSession.user_role
    4. Every query passes the role to rbac/access_control.py
    5. access_control.py filters the vector DB query:
       WHERE 'user_role' = ANY(allowed_roles) AND is_active = TRUE
    6. The LLM only sees context chunks the user's role can access
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import List


class RoleName(str, Enum):
    """
    All valid role names in the system.
    
    Using an Enum prevents typos — you cannot accidentally use
    "l1_operations" instead of "L1_Operations".
    
    These must match EXACTLY what is stored in document.allowed_roles
    and user_session.user_role.
    """
    L1_OPERATIONS   = "L1_Operations"   # Front-line operations staff (most common role)
    L2_OPERATIONS   = "L2_Operations"   # Senior operations — can see escalated content
    COMPLIANCE      = "Compliance"       # Compliance team — regulatory documents
    RISK            = "Risk"             # Risk team — risk frameworks and thresholds
    AML             = "AML"             # Anti-Money Laundering team — sensitive investigations
    HR              = "HR"              # Human Resources — HR policies and employee comms
    MANAGEMENT      = "Management"      # Managers — can see cross-functional content
    ADMIN           = "Admin"           # System administrators — audit logs and all content
    READONLY        = "ReadOnly"        # View-only access (e.g., auditors with restricted scope)


@dataclass
class RoleDefinition:
    """
    Complete definition of a role's permissions and scope.
    
    Fields:
        name:               The role identifier (matches RoleName enum)
        display_name:       Human-readable name shown in the UI
        description:        What this role represents
        allowed_domains:    Which knowledge domains this role can query
        allowed_sensitivity: Which sensitivity levels this role can access
        can_view_audit_logs: Whether this role can access audit log data
        notes:              Any important caveats about this role
    """
    name: str
    display_name: str
    description: str
    allowed_domains: List[str]
    allowed_sensitivity: List[str]   # Must be subset of ALL_SENSITIVITY_LEVELS
    can_view_audit_logs: bool = False
    notes: str = ""


# ── Sensitivity Level Hierarchy ───────────────────────────────────
# Higher = more restricted. A role at level N can access levels 0..N.
SENSITIVITY_HIERARCHY = [
    "Public",        # 0 — Anyone can see
    "Internal",      # 1 — All authenticated employees
    "Restricted",    # 2 — Specific teams only
    "Confidential",  # 3 — Named roles only (AML, Compliance, Senior Management)
]

# ── Knowledge Domains ─────────────────────────────────────────────
ALL_DOMAINS = [
    "general",          # General operations knowledge (SOPs, product guides)
    "wire_transfer",    # Wire transfer procedures and limits
    "compliance",       # Regulatory compliance policies
    "risk",             # Risk frameworks and thresholds
    "aml",              # Anti-Money Laundering procedures (SENSITIVE)
    "hr",               # HR policies, leave, benefits
    "onboarding",       # New joiner guides and training material
    "exceptions",       # Exception handling procedures
    "audit",            # Audit-related documents
    "it_support",       # IT procedures and system guides
]


# ── Role Definitions ──────────────────────────────────────────────
ROLE_DEFINITIONS: dict[str, RoleDefinition] = {

    RoleName.L1_OPERATIONS: RoleDefinition(
        name=RoleName.L1_OPERATIONS,
        display_name="L1 Operations Staff",
        description=(
            "Front-line operations staff handling day-to-day transactions, "
            "queries, and standard exception processing."
        ),
        allowed_domains=["general", "wire_transfer", "onboarding", "exceptions", "it_support"],
        allowed_sensitivity=["Public", "Internal"],
        can_view_audit_logs=False,
        notes="Cannot access AML, risk frameworks, or compliance policy documents.",
    ),

    RoleName.L2_OPERATIONS: RoleDefinition(
        name=RoleName.L2_OPERATIONS,
        display_name="L2 Senior Operations",
        description=(
            "Senior operations staff who handle escalated exceptions and "
            "have visibility into broader operational procedures."
        ),
        allowed_domains=["general", "wire_transfer", "onboarding", "exceptions", "it_support", "compliance"],
        allowed_sensitivity=["Public", "Internal", "Restricted"],
        can_view_audit_logs=False,
    ),

    RoleName.COMPLIANCE: RoleDefinition(
        name=RoleName.COMPLIANCE,
        display_name="Compliance Team",
        description=(
            "Compliance officers responsible for regulatory adherence, "
            "policy management, and compliance monitoring."
        ),
        allowed_domains=["general", "compliance", "risk", "wire_transfer", "exceptions", "audit"],
        allowed_sensitivity=["Public", "Internal", "Restricted", "Confidential"],
        can_view_audit_logs=True,
        notes="Can access all compliance and regulatory documents including Confidential level.",
    ),

    RoleName.RISK: RoleDefinition(
        name=RoleName.RISK,
        display_name="Risk Team",
        description=(
            "Risk management team handling risk frameworks, thresholds, "
            "and risk reporting."
        ),
        allowed_domains=["general", "risk", "compliance", "wire_transfer", "exceptions"],
        allowed_sensitivity=["Public", "Internal", "Restricted", "Confidential"],
        can_view_audit_logs=False,
    ),

    RoleName.AML: RoleDefinition(
        name=RoleName.AML,
        display_name="AML Team",
        description=(
            "Anti-Money Laundering analysts handling suspicious activity "
            "investigations and AML policy compliance."
        ),
        allowed_domains=["general", "aml", "compliance", "risk", "wire_transfer", "exceptions"],
        allowed_sensitivity=["Public", "Internal", "Restricted", "Confidential"],
        can_view_audit_logs=False,
        notes=(
            "AML domain documents are ONLY accessible by AML role. "
            "Even Compliance role cannot access aml domain unless explicitly added to allowed_roles."
        ),
    ),

    RoleName.HR: RoleDefinition(
        name=RoleName.HR,
        display_name="Human Resources",
        description="HR team managing employee policies, benefits, and onboarding.",
        allowed_domains=["general", "hr", "onboarding"],
        allowed_sensitivity=["Public", "Internal", "Restricted"],
        can_view_audit_logs=False,
        notes="HR documents tagged Confidential are only accessible by HR and Management.",
    ),

    RoleName.MANAGEMENT: RoleDefinition(
        name=RoleName.MANAGEMENT,
        display_name="Management",
        description=(
            "Department managers and senior leadership who need cross-functional "
            "visibility for decision-making."
        ),
        allowed_domains=ALL_DOMAINS,   # Managers can query all domains
        allowed_sensitivity=["Public", "Internal", "Restricted", "Confidential"],
        can_view_audit_logs=True,
        notes="Broad access but AML documents still require explicit allowed_roles tagging.",
    ),

    RoleName.ADMIN: RoleDefinition(
        name=RoleName.ADMIN,
        display_name="System Administrator",
        description="System administrators with full access for maintenance and auditing.",
        allowed_domains=ALL_DOMAINS,
        allowed_sensitivity=["Public", "Internal", "Restricted", "Confidential"],
        can_view_audit_logs=True,
        notes=(
            "Admin role is for system administration only — not for bypassing "
            "RBAC on AML investigations. All admin queries are logged and reviewed."
        ),
    ),

    RoleName.READONLY: RoleDefinition(
        name=RoleName.READONLY,
        display_name="Read-Only Auditor",
        description="External auditors or temporary access accounts with read-only scope.",
        allowed_domains=["general", "compliance", "audit"],
        allowed_sensitivity=["Public", "Internal"],
        can_view_audit_logs=False,
        notes="Very restricted scope. Typically used for external audit engagements.",
    ),
}


def get_role(role_name: str) -> RoleDefinition:
    """
    Retrieves a role definition by name.
    
    Raises ValueError if the role doesn't exist — prevents the system
    from silently operating with an unknown role.
    
    Usage:
        role = get_role("L1_Operations")
        print(role.allowed_domains)
        # → ['general', 'wire_transfer', 'onboarding', 'exceptions', 'it_support']
    """
    if role_name not in ROLE_DEFINITIONS:
        raise ValueError(
            f"Unknown role: '{role_name}'. "
            f"Valid roles are: {list(ROLE_DEFINITIONS.keys())}"
        )
    return ROLE_DEFINITIONS[role_name]


def get_all_role_names() -> List[str]:
    """Returns list of all valid role name strings."""
    return [r.value for r in RoleName]


def role_can_access_domain(role_name: str, domain: str) -> bool:
    """
    Quick check: can a given role access a given knowledge domain?
    
    Usage:
        role_can_access_domain("L1_Operations", "aml")  → False
        role_can_access_domain("AML", "aml")             → True
    """
    role = get_role(role_name)
    return domain in role.allowed_domains


def role_can_access_sensitivity(role_name: str, sensitivity: str) -> bool:
    """
    Quick check: can a given role access content at a given sensitivity level?
    
    Usage:
        role_can_access_sensitivity("L1_Operations", "Confidential")  → False
        role_can_access_sensitivity("Compliance", "Confidential")     → True
    """
    role = get_role(role_name)
    return sensitivity in role.allowed_sensitivity