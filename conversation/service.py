"""会话服务门面模块。"""

from __future__ import annotations

from typing import Protocol

from conversation.mysql_store import MySQLConversationStore
from conversation.types import ConversationRecord, ConversationRole, ConversationSummary


class ConversationStoreProtocol(Protocol):
    def get(self, session_id: str, user_id: str) -> ConversationRecord | None: ...
    def save(self, record: ConversationRecord) -> ConversationRecord: ...
    def append_messages(
        self,
        user_id: str,
        session_id: str,
        messages: list[tuple[ConversationRole, str]],
    ) -> ConversationRecord: ...
    def list(self, user_id: str) -> list[ConversationSummary]: ...
    def delete(self, session_id: str, user_id: str) -> bool: ...


class ConversationService:
    """会话业务门面类。

    :param store: 可选的底层存储实例，方便测试时注入 Mock。
    """

    def __init__(self, store: ConversationStoreProtocol | None = None):
        self.store = store or MySQLConversationStore()

    def append_turn(
        self,
        user_id: str,
        session_id: str,
        user_message: str,
        assistant_message: str | None,
    ) -> ConversationRecord:
        """追加一轮「用户 → 助手」的完整对话到指定会话。

        :param user_id: 用户 id，用于权限校验。
        :param session_id: 会话 id。
        :param user_message: 用户本轮发送的消息正文。
        :param assistant_message: 助手本轮回复的正文；为 None 或空串时不追加。
        :return: 已落盘的完整会话记录。
        """
        messages: list[tuple[ConversationRole, str]] = [("user", user_message)]
        if assistant_message:
            messages.append(("assistant", assistant_message))

        return self.store.append_messages(
            user_id=user_id,
            session_id=session_id,
            messages=messages,
        )

    def list_conversations(self, user_id: str) -> list[ConversationSummary]:
        """列出指定用户的所有会话摘要。

        摘要不包含具体消息内容，按 updated_at 倒序排列。

        :param user_id: 用户 id。
        :return: ConversationSummary 列表。
        """
        return self.store.list(user_id=user_id)

    def get_conversation(self, user_id: str, session_id: str) -> ConversationRecord | None:
        """读取指定会话的完整记录（含全部消息列表）。

        :param user_id: 用户 id（做权限校验用）。
        :param session_id: 会话 id。
        :return: 完整会话记录；不存在或无权限时返回 None。
        """
        return self.store.get(session_id=session_id, user_id=user_id)

    def delete_conversation(self, user_id: str, session_id: str) -> bool:
        """删除指定会话。

        :param user_id: 用户 id（做权限校验用）。
        :param session_id: 会话 id。
        :return: True 表示成功删除；False 表示不存在或无权限。
        """
        return self.store.delete(session_id=session_id, user_id=user_id)
