"""记忆模块门面服务模块。"""

from __future__ import annotations

from typing import Protocol

from memory.context_builder import format_memory_context
from memory.extractor import extract_memory_candidates
from memory.retriever import MemoryRetriever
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
    """记忆服务门面类。"""

    def __init__(self, store: MemoryStoreProtocol | None = None):
        if store is None:
            from memory.mysql_store import MySQLMemoryStore
            store = MySQLMemoryStore()
        self.store = store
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
        """构建供 LLM 使用的记忆上下文文本。"""
        context, _records = self.build_context_with_records(user_id=user_id, query=query, limit=limit)
        return context

    def remember(
        self,
        user_id: str,
        user_message: str,
        assistant_message: str | None = None,
    ) -> list[MemoryRecord]:
        """从用户消息中提取候选记忆并保存到持久化存储。"""
        candidates = extract_memory_candidates(user_message, assistant_message)
        stored_records: list[MemoryRecord] = []

        for candidate in candidates:
            stored_records.append(self.store.upsert_candidate(user_id=user_id, candidate=candidate))

        return stored_records
