from __future__ import annotations

from memory.context_builder import format_memory_context
from memory.extractor import extract_memory_candidates
from memory.retriever import MemoryRetriever
from memory.store import SQLiteMemoryStore
from memory.types import MemoryRecord


class MemoryService:
    def __init__(self, store: SQLiteMemoryStore | None = None):
        self.store = store or SQLiteMemoryStore()
        self.retriever = MemoryRetriever(self.store)

    def build_context(self, user_id: str, query: str, limit: int = 5) -> str:
        records = self.retriever.retrieve(user_id=user_id, query=query, limit=limit)
        return format_memory_context(records)

    def remember(
        self,
        user_id: str,
        user_message: str,
        assistant_message: str | None = None,
    ) -> list[MemoryRecord]:
        candidates = extract_memory_candidates(user_message, assistant_message)
        stored_records: list[MemoryRecord] = []

        for candidate in candidates:
            stored_records.append(self.store.upsert_candidate(user_id=user_id, candidate=candidate))

        return stored_records