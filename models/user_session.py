"""
models/user_session.py
======================
PURPOSE:
    Tracks active user sessions and binds a user to their role
    for the duration of a session.

WHY TRACK SESSIONS:
    1. JWT tokens alone don't give us server-side control.
       If a user's role changes mid-session (e.g., they move teams),
       we can invalidate their session here without waiting for the
       token to expire.
    
    2. Session-scoped chat history: The chatbot maintains context
       across a conversation ("what about the wire limit you just
       mentioned?"). This needs a session anchor.
    
    3. Audit correlation: Every AuditLog entry references a session_id.
       This lets compliance teams see the full conversation flow.
    
    4. Security: We can detect and terminate suspicious sessions
       (multiple concurrent logins from different IPs, etc.)

SESSION LIFECYCLE:
    Login  → session created, is_active=True
    Logout → session closed, is_active=False, ended_at set
    Expiry → background job marks sessions inactive after jwt_expiry_minutes
    
    Chat history is CLEARED when the session ends (sensitive data
    must not persist beyond the allowed scope).
"""

from typing import Optional

from sqlalchemy import Boolean, String, Text
from sqlalchemy.dialects.postgresql import JSON
from sqlalchemy.orm import Mapped, mapped_column

from models.base import Base, TimestampMixin, UUIDMixin


class UserSession(Base, UUIDMixin, TimestampMixin):
    """
    An active or recently closed user session.
    
    Table name: user_sessions
    """
    __tablename__ = "user_sessions"

    # ── User Identity ─────────────────────────────────────────
    user_id: Mapped[str] = mapped_column(
        String(255),
        nullable=False,
        index=True,
        comment="User identifier from identity provider"
    )
    user_email: Mapped[Optional[str]] = mapped_column(
        String(255),
        nullable=True,
    )
    user_display_name: Mapped[Optional[str]] = mapped_column(
        String(255),
        nullable=True,
        comment="Display name for UI and audit log readability"
    )

    # ── Role Binding ──────────────────────────────────────────
    user_role: Mapped[str] = mapped_column(
        String(100),
        nullable=False,
        comment=(
            "The role assigned at login from the identity provider's group membership. "
            "Example: 'L1_Operations', 'Compliance', 'Risk'. "
            "This is the role used for ALL RBAC decisions during this session."
        )
    )
    role_source: Mapped[str] = mapped_column(
        String(50),
        nullable=False,
        default="identity_provider",
        comment="How the role was assigned: 'identity_provider' | 'manual_override' | 'default'"
    )

    # ── Session State ─────────────────────────────────────────
    is_active: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=True,
        index=True,
    )
    started_at: Mapped[str] = mapped_column(
        String(50),
        nullable=False,
        comment="ISO 8601 timestamp when session was created"
    )
    ended_at: Mapped[Optional[str]] = mapped_column(
        String(50),
        nullable=True,
        comment="ISO 8601 timestamp when session ended. None if still active."
    )
    expires_at: Mapped[str] = mapped_column(
        String(50),
        nullable=False,
        comment="ISO 8601 timestamp when the session JWT expires"
    )

    # ── Chat History (Session-Scoped) ─────────────────────────
    chat_history: Mapped[Optional[list]] = mapped_column(
        JSON,
        nullable=True,
        default=list,
        comment=(
            "List of {role, content} dicts representing the conversation. "
            "Example: [{'role': 'user', 'content': 'What is the wire limit?'}, "
            "          {'role': 'assistant', 'content': 'The limit is...'}] "
            "IMPORTANT: This field is SET TO NULL when the session ends. "
            "Sensitive conversation content must not persist beyond the session."
        )
    )

    # ── Connection Metadata ───────────────────────────────────
    ip_address: Mapped[Optional[str]] = mapped_column(
        String(45),
        nullable=True,
        comment="IPv4 or IPv6 address of the user's connection (for security monitoring)"
    )
    user_agent: Mapped[Optional[str]] = mapped_column(
        Text,
        nullable=True,
        comment="Browser/client user agent string"
    )

    def __repr__(self) -> str:
        return (
            f"<UserSession id={self.id} user={self.user_id} "
            f"role={self.user_role} active={self.is_active}>"
        )