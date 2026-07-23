from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any
from uuid import uuid4

from memory.policy import normalize_text
from memory.types import MemoryCandidate, MemoryRecord
from utils.path_tool import get_abs_path

DEFAULT_MEMORY_DB_PATH = get_abs_path("data/user_memory.sqlite3")
_UTC_FORMAT = "%Y-%m-%dT%H:%M:%SZ"


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime(_UTC_FORMAT)


def _parse_utc(value: str) -> datetime:
    return datetime.strptime(value, _UTC_FORMAT).replace(tzinfo=timezone.utc)


class SQLiteMemoryStore:
    def __init__(self, db_path: str | None = None):
        self.db_path = Path(db_path or DEFAULT_MEMORY_DB_PATH)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._ensure_schema()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(str(self.db_path), timeout=30)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON;")
        connection.execute("PRAGMA journal_mode = WAL;")
        return connection

    def _ensure_schema(self) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS memories (
                    id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    type TEXT NOT NULL,
                    scope TEXT NOT NULL,
                    content TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    source TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    expires_at TEXT
                )
                """
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_memories_user_updated ON memories(user_id, updated_at DESC)"
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_memories_user_type_scope ON memories(user_id, type, scope)"
            )

    def _row_to_record(self, row: sqlite3.Row) -> MemoryRecord:
        return MemoryRecord(
            id=row["id"],
            user_id=row["user_id"],
            type=row["type"],
            scope=row["scope"],
            content=row["content"],
            confidence=float(row["confidence"]),
            source=row["source"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            expires_at=row["expires_at"],
        )

    def _find_exact_record(
        self,
        connection: sqlite3.Connection,
        user_id: str,
        candidate: MemoryCandidate,
    ) -> MemoryRecord | None:
        cursor = connection.execute(
            """
            SELECT *
            FROM memories
            WHERE user_id = ? AND type = ? AND scope = ? AND content = ?
            ORDER BY updated_at DESC
            LIMIT 1
            """,
            (user_id, candidate.type, candidate.scope, normalize_text(candidate.content)),
        )
        row = cursor.fetchone()
        return self._row_to_record(row) if row else None

    def upsert_candidate(self, user_id: str, candidate: MemoryCandidate) -> MemoryRecord:
        normalized_content = normalize_text(candidate.content)
        now = _utc_now()

        with self._connect() as connection:
            existing = self._find_exact_record(connection, user_id, candidate)
            if existing:
                merged_confidence = max(existing.confidence, candidate.confidence)
                expires_at = candidate.expires_at or existing.expires_at
                connection.execute(
                    """
                    UPDATE memories
                    SET confidence = ?, source = ?, updated_at = ?, expires_at = ?
                    WHERE id = ?
                    """,
                    (
                        merged_confidence,
                        candidate.source,
                        now,
                        expires_at,
                        existing.id,
                    ),
                )
                return MemoryRecord(
                    id=existing.id,
                    user_id=existing.user_id,
                    type=existing.type,
                    scope=existing.scope,
                    content=existing.content,
                    confidence=merged_confidence,
                    source=candidate.source,
                    created_at=existing.created_at,
                    updated_at=now,
                    expires_at=expires_at,
                )

            record = MemoryRecord(
                id=uuid4().hex,
                user_id=user_id,
                type=candidate.type,
                scope=candidate.scope,
                content=normalized_content,
                confidence=candidate.confidence,
                source=candidate.source,
                created_at=now,
                updated_at=now,
                expires_at=candidate.expires_at,
            )
            connection.execute(
                """
                INSERT INTO memories (
                    id, user_id, type, scope, content,
                    confidence, source, created_at, updated_at, expires_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.id,
                    record.user_id,
                    record.type,
                    record.scope,
                    record.content,
                    record.confidence,
                    record.source,
                    record.created_at,
                    record.updated_at,
                    record.expires_at,
                ),
            )
            return record

    def list_memories(
        self,
        user_id: str,
        limit: int | None = None,
        active_only: bool = True,
    ) -> list[MemoryRecord]:
        now = _utc_now()
        query = "SELECT * FROM memories WHERE user_id = ?"
        params: list[Any] = [user_id]

        if active_only:
            query += " AND (expires_at IS NULL OR expires_at > ?)"
            params.append(now)

        query += " ORDER BY updated_at DESC"
        if limit is not None:
            query += " LIMIT ?"
            params.append(limit)

        with self._connect() as connection:
            rows = connection.execute(query, params).fetchall()
        return [self._row_to_record(row) for row in rows]

    def search_memories(
        self,
        user_id: str,
        query_text: str,
        limit: int = 5,
        active_only: bool = True,
    ) -> list[MemoryRecord]:
        query_text = normalize_text(query_text)
        records = self.list_memories(user_id=user_id, limit=None, active_only=active_only)
        if not records:
            return []

        now = datetime.now(timezone.utc)
        scored_records: list[tuple[float, MemoryRecord]] = []

        for record in records:
            content_ratio = SequenceMatcher(None, query_text.lower(), record.content.lower()).ratio() if query_text else 0.0
            age_days = max((now - _parse_utc(record.updated_at)).total_seconds() / 86400.0, 0.0)
            recency_score = 1.0 / (1.0 + age_days)
            confidence_score = min(max(record.confidence, 0.0), 1.0)
            score = (0.55 * content_ratio) + (0.25 * confidence_score) + (0.20 * recency_score)
            scored_records.append((score, record))

        scored_records.sort(key=lambda item: (item[0], item[1].updated_at), reverse=True)
        return [record for _, record in scored_records[:limit]]

    def delete_memory(self, memory_id: str) -> bool:
        with self._connect() as connection:
            cursor = connection.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
            return cursor.rowcount > 0

    def clear_user_memories(self, user_id: str) -> int:
        with self._connect() as connection:
            cursor = connection.execute("DELETE FROM memories WHERE user_id = ?", (user_id,))
            return cursor.rowcount