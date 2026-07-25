"""记忆模块门面服务模块。

本模块定义了 :class:`MemoryService` 类，它是整个记忆子系统的统一入口（门面模式）。
它内部整合了四个核心能力：

* 提取（extractor）：从用户的聊天消息中自动识别可能需要记住的候选信息；
* 检索（retriever）：根据用户当前的问题，从已有的记忆中搜索相关条目；
* 存储（store）：把记忆条目持久化到数据库中，支持长期保存；
* 格式化（context_builder）：把检索到的记忆条目拼成自然语言文本，方便追加到 LLM 的系统提示词里。

对外只暴露两个主要方法：

* :meth:`MemoryService.build_context` —— 做「搜索 + 格式化」，生成可供 LLM 使用的记忆上下文；
* :meth:`MemoryService.remember` —— 做「提取 + 保存」，把用户消息里的重要偏好存下来。

这样上层业务代码只需跟 ``MemoryService`` 一个对象打交道，而不用关心记忆子系统内部的复杂分工。
"""

from __future__ import annotations

import os
from typing import Protocol

from memory.context_builder import format_memory_context
from memory.extractor import extract_memory_candidates
from memory.retriever import MemoryRetriever
from memory.store import SQLiteMemoryStore
from memory.types import MemoryCandidate, MemoryRecord


class MemoryStoreProtocol(Protocol):
    def upsert_candidate(self, user_id: str, candidate: MemoryCandidate) -> MemoryRecord: ...
    def list_memories(
        self,
        user_id: str,
        limit: int | None = None,
        active_only: bool = True,
    ) -> list[MemoryRecord]: ...
    def search_memories(
        self,
        user_id: str,
        query_text: str,
        limit: int = 5,
        active_only: bool = True,
    ) -> list[MemoryRecord]: ...
    def mark_memories_used(self, memory_ids: list[str]) -> None: ...
    def update_memory(
        self,
        memory_id: str,
        *,
        content: str | None = None,
        confidence: float | None = None,
        status: str | None = None,
        lifecycle: str | None = None,
        expires_at: str | None = None,
        metadata: dict[str, object] | None = None,
    ) -> MemoryRecord | None: ...
    def delete_memory(self, memory_id: str) -> bool: ...
    def clear_user_memories(self, user_id: str) -> int: ...


class MemoryService:
    """记忆服务门面类。

    这是一个轻量级的「门面（Facade）」对象，把记忆提取、检索、存储、格式化四步工作串起来。
    初始化时如果没有传入自定义的存储对象，会根据配置自动选择：
    - 如果配置了 MySQL（DATABASE_TYPE=mysql），使用 MySQLMemoryStore；
    - 否则使用默认的 SQLiteMemoryStore。

    :param store: 可选的持久化存储实例。若为 ``None`` 则根据配置自动选择存储类型。
    """

    def __init__(self, store: MemoryStoreProtocol | None = None):
        if store:
            self.store = store
        elif os.getenv("DATABASE_TYPE", "").lower() == "mysql":
            from memory.mysql_store import MySQLMemoryStore
            self.store = MySQLMemoryStore()
        else:
            self.store = SQLiteMemoryStore()
        self.retriever = MemoryRetriever(self.store)

    def build_context_with_records(
        self,
        user_id: str,
        query: str,
        limit: int = 5,
    ) -> tuple[str, list[MemoryRecord]]:
        """构建记忆上下文，并返回本次实际注入的记忆记录。"""
        records = self.retriever.retrieve(user_id=user_id, query=query, limit=limit)
        self.store.mark_memories_used([record.id for record in records])
        return format_memory_context(records), records

    def build_context(self, user_id: str, query: str, limit: int = 5) -> str:
        """构建供 LLM 使用的记忆上下文文本。

        执行流程：
        1. 根据用户当前的 ``query``（问题），在该用户的记忆库中做相似度检索；
        2. 把检索结果交给 :func:`~memory.context_builder.format_memory_context`
           拼成结构化的自然语言段落；
        3. 返回空字符串或一段可以直接追加到系统提示词末尾的文本。

        :param user_id: 用户的唯一标识，用于区分不同用户的记忆。
        :param query: 用户当前的问题或输入，用来做记忆相关性匹配。
        :param limit: 最多返回多少条记忆，默认 5 条。
        :return: 格式化后的记忆上下文字符串；如果没有相关记忆则返回空串。
        """
        context, _records = self.build_context_with_records(user_id=user_id, query=query, limit=limit)
        return context

    def remember(
        self,
        user_id: str,
        user_message: str,
        assistant_message: str | None = None,
    ) -> list[MemoryRecord]:
        """从用户消息中提取候选记忆并保存到持久化存储。

        执行流程：
        1. 调用 :func:`~memory.extractor.extract_memory_candidates` 对
           ``user_message`` 做分句、关键词匹配，产出 0 到多条候选记忆；
        2. 对每一条候选，调用 store 的 upsert 接口：
           - 若数据库中已有完全相同的 (user_id, type, scope, content) 条目，则更新置信度和时间；
           - 否则插入一条新记忆；
        3. 返回最终落库的 :class:`~memory.types.MemoryRecord` 列表（含数据库分配的 id 与时间戳）。

        :param user_id: 用户的唯一标识，记忆会归属到该用户。
        :param user_message: 用户本轮发送的原始消息文本。
        :param assistant_message: 助手的回复文本（当前版本未使用，保留用于未来基于回复反向提取）。
        :return: 本次实际保存/更新的记忆记录列表。
        """
        # 第一步：从用户消息中自动抽取记忆候选
        candidates = extract_memory_candidates(user_message, assistant_message)
        stored_records: list[MemoryRecord] = []

        # 第二步：逐条执行「不存在则插入、已存在则更新」的 upsert 操作
        for candidate in candidates:
            stored_records.append(self.store.upsert_candidate(user_id=user_id, candidate=candidate))

        return stored_records
