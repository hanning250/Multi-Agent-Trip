"""会话服务门面模块。

本模块定义 :class:`ConversationService` 类，它是「会话（conversation）」子系统
对外暴露的统一门面（Facade 模式）。底层实际的持久化工作由
:class:`~conversation.store.JsonConversationStore` 或
:class:`~conversation.mysql_store.MySQLConversationStore` 负责，
根据配置自动选择。

``ConversationService`` 负责把底层操作整理成更贴近业务语义的四个方法：

* :meth:`append_turn` —— 追加一轮对话（用户消息 + 可选的助手回复）；
* :meth:`list_conversations` —— 列出该用户的所有会话摘要（不含消息正文，轻量）；
* :meth:`get_conversation` —— 读取指定会话的完整记录（含全部消息）；
* :meth:`delete_conversation` —— 删除一个指定的会话文件。

上层路由/API 层应该只跟 ``ConversationService`` 打交道，
不要直接操作底层的 store，这样未来换存储后端时只需改本文件。
"""

from __future__ import annotations

import os
from typing import Protocol

from conversation.store import JsonConversationStore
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

    构造时如果没有传入自定义的 store，会根据配置自动选择：
    - 如果配置了 MySQL（DATABASE_TYPE=mysql），使用 MySQLConversationStore；
    - 否则使用默认的 :class:`~conversation.store.JsonConversationStore`。

    :param store: 可选的底层存储实例，方便测试时注入 Mock。
    """

    def __init__(self, store: ConversationStoreProtocol | None = None):
        if store:
            self.store = store
        elif os.getenv("DATABASE_TYPE", "").lower() == "mysql":
            from conversation.mysql_store import MySQLConversationStore
            self.store = MySQLConversationStore()
        else:
            self.store = JsonConversationStore()

    def append_turn(
        self,
        user_id: str,
        session_id: str,
        user_message: str,
        assistant_message: str | None,
    ) -> ConversationRecord:
        """追加一轮「用户 → 助手」的完整对话到指定会话。

        处理逻辑：
        1. 组装一个消息列表：用户消息必定有；如果 ``assistant_message`` 非空，
           则再追加一条助手消息；
        2. 把这两条消息（或一条）交给 ``store.append_messages``，
           它会负责：会话不存在就新建、存在就追加到已有消息末尾、刷新时间戳；
        3. 返回完整的 :class:`~conversation.types.ConversationRecord`。

        :param user_id: 用户 id，用来做权限校验（防止跨用户访问会话）。
        :param session_id: 会话 id。
        :param user_message: 用户本轮发送的消息正文。
        :param assistant_message: 助手本轮回复的正文；为 ``None`` 或空串时不追加。
        :return: 已落盘的完整会话记录（含所有历史消息）。
        """
        # 先放入用户消息（角色固定是 "user"）
        messages: list[tuple[ConversationRole, str]] = [("user", user_message)]
        # 如果助手回复了有效内容，再追加一条 "assistant" 角色的消息
        if assistant_message:
            messages.append(("assistant", assistant_message))

        # 把组装好的消息列表交给底层 store 处理
        return self.store.append_messages(
            user_id=user_id,
            session_id=session_id,
            messages=messages,
        )

    def list_conversations(self, user_id: str) -> list[ConversationSummary]:
        """列出指定用户的所有会话摘要。

        摘要不包含具体消息内容，只有会话标题、创建时间、更新时间、消息数等轻量信息，
        适合前端会话列表页使用。返回列表已按 ``updated_at`` 倒序（最新的排最前）。

        :param user_id: 用户 id，只会返回属于该用户的会话。
        :return: :class:`~conversation.types.ConversationSummary` 列表。
        """
        return self.store.list(user_id=user_id)

    def get_conversation(self, user_id: str, session_id: str) -> ConversationRecord | None:
        """读取指定会话的完整记录（含全部消息列表）。

        底层 :meth:`~conversation.store.JsonConversationStore.get` 会做
        ``user_id`` 校验：如果会话存在但归属的 user_id 与传入的不一致，
        返回 ``None``，防止越权访问。

        :param user_id: 用户 id（做权限校验用）。
        :param session_id: 会话 id。
        :return: 完整会话记录；不存在或无权限时返回 ``None``。
        """
        return self.store.get(session_id=session_id, user_id=user_id)

    def delete_conversation(self, user_id: str, session_id: str) -> bool:
        """删除指定会话对应的 JSON 文件。

        删除前会先执行一次 ``get``，做 user_id 的权限校验——防止用户
        通过猜测 session_id 删掉别人的会话。

        :param user_id: 用户 id（做权限校验用）。
        :param session_id: 会话 id。
        :return: ``True`` 表示成功删除；``False`` 表示不存在或无权限。
        """
        return self.store.delete(session_id=session_id, user_id=user_id)
