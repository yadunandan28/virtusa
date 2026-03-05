"""
rbac/access_control.py
======================
PURPOSE:
    Contains the runtime access control logic used at query time.
    
    This is the function called inside every retrieval operation to
    ensure a user only gets results their role permits.

WHERE IT IS CALLED:
    Phase 3 — Vector DB queries: metadata filter passed to ChromaDB/Milvus
    Phase 3 — PostgreSQL queries: WHERE clause added to table_records/email queries
    Phase 4 — LangGraph RBACNode: builds the access context for the entire pipeline
    Phase 4 — LangGraph RetrievalNode: passes filters to hybrid search

THE THREE-LAYER ENFORCEMENT MODEL:
    Layer 1: Domain check  — is the query domain in the user's allowed_domains?
    Layer 2: Sensitivity   — is the document's sensitivity within the user's clearance?
    Layer 3: Role array    — is the user's role in the document's allowed_roles array?
    
    ALL THREE must pass. If any fails, the document is not returned.
    This prevents documents being visible due to a single configuration mistake.

EXAMPLE FLOW:
    User:   role="L1_Operations", query domain="aml"
    
    Layer 1: "aml" NOT in L1_Operations.allowed_domains  → BLOCKED
    Response: "You don't have access to AML knowledge base"
    
    ---
    
    User:   role="AML", query domain="aml"
    
    Layer 1: "aml" IN AML.allowed_domains               → PASS
    Layer 2: AML clearance=Confidential (3) ≥ doc sensitivity=Restricted (2) → PASS
    Layer 3: "AML" IN doc.allowed_roles                 → PASS
    Response: Document retrieved and included in context ✓
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from config.logging_config import get_logger
from rbac.roles import RoleName, get_role, role_can_access_domain
from rbac.sensitivity import can_access

logger = get_logger(__name__)


@dataclass
class AccessContext:
    """
    Bundles all access control information for a single user query.
    
    Built once per query in the LangGraph RBACNode and passed
    to all downstream nodes (retrieval, generation, logging).
    
    Fields:
        user_id:         The authenticated user's identifier
        user_role:       Their role (validated against RoleName enum)
        session_id:      Current session ID
        query_domain:    The domain classified for this query (set by ClassifierNode)
        domain_allowed:  Whether this role can access the query domain
        metadata_filter: The filter dict passed to the vector database
        sql_filter:      The filter conditions for PostgreSQL queries
    """
    user_id: str
    user_role: str
    session_id: str
    query_domain: Optional[str] = None
    domain_allowed: bool = True
    metadata_filter: Dict[str, Any] = None
    sql_conditions: List[str] = None

    def __post_init__(self):
        if self.metadata_filter is None:
            self.metadata_filter = {}
        if self.sql_conditions is None:
            self.sql_conditions = []


class AccessController:
    """
    Builds and evaluates access control for a user session.
    
    Usage (in LangGraph RBACNode):
        controller = AccessController()
        context = controller.build_access_context(
            user_id="u-123",
            user_role="L1_Operations",
            session_id="sess-abc",
            query_domain="wire_transfer"   # set by ClassifierNode
        )
        if not context.domain_allowed:
            return {"error": "access_denied", "domain": query_domain}
        
        # Pass context to retrieval:
        results = vector_db.query(
            query_embedding=embedding,
            metadata_filter=context.metadata_filter,
            n_results=10,
        )
    """

    def build_access_context(
        self,
        user_id: str,
        user_role: str,
        session_id: str,
        query_domain: Optional[str] = None,
    ) -> AccessContext:
        """
        Builds the complete AccessContext for a query.
        
        Steps:
        1. Validates the role exists
        2. Checks if the query domain is allowed for this role
        3. Builds the vector DB metadata filter
        4. Builds the SQL WHERE conditions
        5. Logs the access decision
        
        Returns an AccessContext with domain_allowed=False if access
        should be denied — the RAG node must check this before retrieval.
        """
        # Step 1: Validate role
        try:
            role_def = get_role(user_role)
        except ValueError:
            logger.warning(
                "rbac_unknown_role",
                user_id=user_id,
                user_role=user_role,
                action="denied",
            )
            return AccessContext(
                user_id=user_id,
                user_role=user_role,
                session_id=session_id,
                query_domain=query_domain,
                domain_allowed=False,
            )

        # Step 2: Check domain access
        domain_allowed = True
        if query_domain:
            domain_allowed = role_can_access_domain(user_role, query_domain)
            if not domain_allowed:
                logger.warning(
                    "rbac_domain_access_denied",
                    user_id=user_id,
                    user_role=user_role,
                    query_domain=query_domain,
                )

        # Step 3: Build vector DB metadata filter
        # ChromaDB/Milvus metadata filter syntax:
        # "where": {"allowed_roles": {"$contains": user_role}, "is_active": {"$eq": True}}
        metadata_filter = self._build_vector_metadata_filter(
            user_role=user_role,
            allowed_sensitivity_levels=role_def.allowed_sensitivity,
        )

        # Step 4: Build SQL WHERE conditions for PostgreSQL queries
        sql_conditions = self._build_sql_conditions(
            user_role=user_role,
            allowed_sensitivity_levels=role_def.allowed_sensitivity,
        )

        logger.info(
            "rbac_access_context_built",
            user_id=user_id,
            user_role=user_role,
            query_domain=query_domain,
            domain_allowed=domain_allowed,
        )

        return AccessContext(
            user_id=user_id,
            user_role=user_role,
            session_id=session_id,
            query_domain=query_domain,
            domain_allowed=domain_allowed,
            metadata_filter=metadata_filter,
            sql_conditions=sql_conditions,
        )

    def _build_vector_metadata_filter(
        self,
        user_role: str,
        allowed_sensitivity_levels: List[str],
    ) -> Dict[str, Any]:
        """
        Builds the metadata filter dict for vector database queries.
        
        ChromaDB format (used in dev):
            {
                "$and": [
                    {"allowed_roles": {"$contains": "L1_Operations"}},
                    {"sensitivity_level": {"$in": ["Public", "Internal"]}},
                    {"is_active": {"$eq": True}}
                ]
            }
        
        Milvus format (used in prod) uses a different syntax but the
        same logical conditions. The vector store adapter layer handles
        the translation (implemented in Phase 3).
        """
        return {
            "$and": [
                {"allowed_roles": {"$contains": user_role}},
                {"sensitivity_level": {"$in": allowed_sensitivity_levels}},
                {"is_active": {"$eq": True}},
            ]
        }

    def _build_sql_conditions(
        self,
        user_role: str,
        allowed_sensitivity_levels: List[str],
    ) -> List[str]:
        """
        Builds SQL WHERE clause conditions for PostgreSQL queries
        (used when retrieving table_records and email_messages).
        
        Returns a list of condition strings to be AND-joined.
        
        Example output:
            [
                "'{role}' = ANY(allowed_roles)",
                "sensitivity_level IN ('Public', 'Internal')",
                "is_active = TRUE"
            ]
        
        Note: In production, use parameterised queries to prevent SQL injection.
        The RBACNode passes these through SQLAlchemy's parameter binding.
        """
        sensitivity_in = ", ".join(f"'{s}'" for s in allowed_sensitivity_levels)
        return [
            f"'{user_role}' = ANY(allowed_roles)",
            f"sensitivity_level IN ({sensitivity_in})",
            "is_active = TRUE",
        ]

    def check_document_access(
        self,
        user_role: str,
        document_allowed_roles: List[str],
        document_sensitivity: str,
    ) -> bool:
        """
        Checks whether a specific user role can access a specific document.
        Used for post-retrieval validation (belt-and-braces check).
        
        Even if the vector DB filter should have excluded the document,
        this double-checks before the content reaches the LLM.
        
        Usage:
            if not controller.check_document_access(
                user_role=context.user_role,
                document_allowed_roles=chunk.allowed_roles,
                document_sensitivity=chunk.sensitivity_level,
            ):
                # Remove this chunk from context before sending to LLM
                filtered_chunks.remove(chunk)
        """
        role_in_allowed = user_role in document_allowed_roles
        sensitivity_ok = can_access(user_role, document_sensitivity)

        if not role_in_allowed or not sensitivity_ok:
            logger.warning(
                "rbac_post_retrieval_block",
                user_role=user_role,
                doc_allowed_roles=document_allowed_roles,
                doc_sensitivity=document_sensitivity,
                role_in_allowed=role_in_allowed,
                sensitivity_ok=sensitivity_ok,
            )
            return False
        return True


# Module-level singleton
access_controller = AccessController()