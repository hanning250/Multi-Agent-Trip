"""会话身份规范化模块。"""

from __future__ import annotations

from dataclasses import dataclass
from uuid import uuid4

DEFAULT_LOCAL_USER_ID = "local-user"


@dataclass(frozen=True)
class ConversationIdentity:
    """会话身份数据类（不可变）。"""

    user_id: str
    session_id: str

    @property
    def thread_id(self) -> str:
        """LangGraph / 多线程 Agent 用的 thread_id，格式为 用户id:会话id。"""
        return f"{self.user_id}:{self.session_id}"


def _normalize_user_id(user_id: str | None) -> str:
    """规范化 user_id。"""
    normalized = (user_id or "").strip()
    return normalized or DEFAULT_LOCAL_USER_ID


def _normalize_session_id(session_id: str | None) -> str:
    """规范化 session_id。"""
    normalized = (session_id or "").strip()
    return normalized or uuid4().hex


def resolve_conversation_identity(
    session_id: str | None,
    user_id: str | None = None,
) -> ConversationIdentity:
    """对外主入口：根据原始的 session_id / user_id 生成规范化的会话身份。"""
    return ConversationIdentity(
        user_id=_normalize_user_id(user_id),
        session_id=_normalize_session_id(session_id),
    )
