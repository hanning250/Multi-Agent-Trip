"""对话模块数据结构定义。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


ConversationRole = Literal["user", "assistant"]


@dataclass(frozen=True)
class ConversationMessage:
    """单条聊天消息的数据结构。"""
    id: str
    role: ConversationRole
    content: str
    created_at: str


@dataclass(frozen=True)
class ConversationRecord:
    """一次完整对话会话的完整记录。"""
    session_id: str
    user_id: str
    title: str
    created_at: str
    updated_at: str
    messages: list[ConversationMessage]


@dataclass(frozen=True)
class ConversationSummary:
    """对话列表页使用的会话摘要信息。"""
    session_id: str
    user_id: str
    title: str
    created_at: str
    updated_at: str
    message_count: int
