"""记忆检索器轻量封装模块。"""

from __future__ import annotations

from typing import TYPE_CHECKING

from memory.types import MemoryRecord

if TYPE_CHECKING:
    from memory.service import MemoryStoreProtocol


class MemoryRetriever:
    """记忆检索器：根据用户当前查询从记忆库中找出最相关的 N 条记录。"""

    def __init__(self, store: "MemoryStoreProtocol"):
        self.store = store

    def retrieve(self, user_id: str, query: str, limit: int = 5) -> list[MemoryRecord]:
        """执行一次记忆检索。"""
        return self.store.search_memories(user_id=user_id, query_text=query, limit=limit)
