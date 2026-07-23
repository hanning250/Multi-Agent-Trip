from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

ConversationRole = Literal["user", "assistant"]


@dataclass(frozen=True)
class ConversationMessage:
    id: str
    role: ConversationRole
    content: str
    created_at: str


@dataclass(frozen=True)
class ConversationRecord:
    session_id: str
    user_id: str
    title: str
    created_at: str
    updated_at: str
    messages: list[ConversationMessage]


@dataclass(frozen=True)
class ConversationSummary:
    session_id: str
    user_id: str
    title: str
    created_at: str
    updated_at: str
    message_count: int