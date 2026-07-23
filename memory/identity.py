from __future__ import annotations

from dataclasses import dataclass
from uuid import uuid4

DEFAULT_LOCAL_USER_ID = "local-user"


@dataclass(frozen=True)
class ConversationIdentity:
    user_id: str
    session_id: str

    @property
    def thread_id(self) -> str:
        return f"{self.user_id}:{self.session_id}"


def _normalize_user_id(user_id: str | None) -> str:
    normalized = (user_id or "").strip()
    return normalized or DEFAULT_LOCAL_USER_ID


def _normalize_session_id(session_id: str | None) -> str:
    normalized = (session_id or "").strip()
    return normalized or uuid4().hex


def resolve_conversation_identity(
    session_id: str | None,
    user_id: str | None = None,
) -> ConversationIdentity:
    return ConversationIdentity(
        user_id=_normalize_user_id(user_id),
        session_id=_normalize_session_id(session_id),
    )