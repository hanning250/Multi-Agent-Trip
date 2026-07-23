from __future__ import annotations

from memory.store import SQLiteMemoryStore
from memory.types import MemoryRecord


class MemoryRetriever:
    def __init__(self, store: SQLiteMemoryStore):
        self.store = store

    def retrieve(self, user_id: str, query: str, limit: int = 5) -> list[MemoryRecord]:
        return self.store.search_memories(user_id=user_id, query_text=query, limit=limit)