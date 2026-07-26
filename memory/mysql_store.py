"""MySQL 记忆存储实现模块。"""

from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from difflib import SequenceMatcher
from typing import Any, cast
from uuid import uuid4

from sqlalchemy import delete, select, update
from sqlalchemy.orm import Session

from db.base import session_scope
from db.models import Memory as MemoryModel
from memory.policy import build_memory_key, normalize_text
from memory.types import (
    MemoryCandidate,
    MemoryLifecycle,
    MemoryRecord,
    MemoryScope,
    MemoryStatus,
    MemoryType,
    MemoryWritePolicy,
)

_SCOPE_PRIORITY = {"trip": 4, "city": 3, "travel": 2, "global": 1}
_TYPE_PRIORITY = {"constraint": 5, "dislike": 4, "preference": 3, "profile": 2, "episodic": 1, "trip_history": 1}
_LIFECYCLE_PRIORITY = {"single_trip": 3, "temporary": 2, "long_term": 1}


def _encode_metadata(metadata: dict[str, Any] | None) -> str:
    return json.dumps(metadata or {}, ensure_ascii=False, sort_keys=True)


def _decode_metadata(value: str | None) -> dict[str, Any]:
    if not value:
        return {}
    try:
        decoded = json.loads(value)
    except json.JSONDecodeError:
        return {}
    return decoded if isinstance(decoded, dict) else {}


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _parse_utc(value: str) -> datetime:
    return datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)


def _datetime_to_str(dt: datetime | None) -> str | None:
    if dt is None:
        return None
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def _str_to_datetime(s: str | None) -> datetime | None:
    if s is None:
        return None
    return datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)


class MySQLMemoryStore:
    def __init__(self, db: Session | None = None):
        self._db = db

    @contextmanager
    def _session(self) -> Iterator[Session]:
        if self._db is not None:
            try:
                yield self._db
                self._db.commit()
            except Exception:
                self._db.rollback()
                raise
            return

        with session_scope() as db:
            yield db

    def _row_to_record(self, row: MemoryModel) -> MemoryRecord:
        return MemoryRecord(
            id=row.id,
            user_id=row.user_id,
            type=cast(MemoryType, row.type),
            scope=cast(MemoryScope, row.scope),
            content=row.content,
            confidence=float(row.confidence),
            source=row.source,
            created_at=_datetime_to_str(row.created_at) or "",
            updated_at=_datetime_to_str(row.updated_at) or "",
            expires_at=_datetime_to_str(row.expires_at),
            memory_key=row.memory_key,
            status=cast(MemoryStatus, row.status),
            lifecycle=cast(MemoryLifecycle, row.lifecycle),
            last_used_at=_datetime_to_str(row.last_used_at),
            write_policy=cast(MemoryWritePolicy, row.write_policy),
            metadata=_decode_metadata(row.metadata_json),
        )

    def _find_exact_record(
        self,
        connection: Session,
        user_id: str,
        candidate: MemoryCandidate,
    ) -> MemoryRecord | None:
        stmt = select(MemoryModel).where(
            MemoryModel.user_id == user_id,
            MemoryModel.type == candidate.type,
            MemoryModel.scope == candidate.scope,
            MemoryModel.content == normalize_text(candidate.content),
        ).order_by(MemoryModel.updated_at.desc()).limit(1)
        row = connection.scalar(stmt)
        return self._row_to_record(row) if row else None

    def upsert_candidate(self, user_id: str, candidate: MemoryCandidate) -> MemoryRecord:
        normalized_content = normalize_text(candidate.content)
        memory_key = candidate.memory_key or build_memory_key(candidate)
        now = _utc_now()

        with self._session() as db:
            existing = self._find_exact_record(db, user_id, candidate)

            if existing:
                merged_confidence = max(existing.confidence, candidate.confidence)
                expires_at = _str_to_datetime(candidate.expires_at) or _str_to_datetime(existing.expires_at)

                db.execute(
                    update(MemoryModel).where(MemoryModel.id == existing.id).values(
                        confidence=merged_confidence,
                        source=candidate.source,
                        updated_at=now,
                        expires_at=expires_at,
                        memory_key=memory_key,
                        status=candidate.status,
                        lifecycle=candidate.lifecycle,
                        write_policy=candidate.write_policy,
                        metadata_json=_encode_metadata(candidate.metadata),
                    )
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
                    updated_at=_datetime_to_str(now) or "",
                    expires_at=_datetime_to_str(expires_at),
                    memory_key=memory_key,
                    status=candidate.status,
                    lifecycle=candidate.lifecycle,
                    last_used_at=existing.last_used_at,
                    write_policy=candidate.write_policy,
                    metadata=candidate.metadata,
                )

            record = MemoryRecord(
                id=uuid4().hex,
                user_id=user_id,
                type=candidate.type,
                scope=candidate.scope,
                content=normalized_content,
                confidence=candidate.confidence,
                source=candidate.source,
                created_at=_datetime_to_str(now) or "",
                updated_at=_datetime_to_str(now) or "",
                expires_at=candidate.expires_at,
                memory_key=memory_key,
                status=candidate.status,
                lifecycle=candidate.lifecycle,
                last_used_at=None,
                write_policy=candidate.write_policy,
                metadata=candidate.metadata,
            )

            db.add(
                MemoryModel(
                    id=record.id,
                    user_id=record.user_id,
                    type=record.type,
                    scope=record.scope,
                    content=record.content,
                    confidence=record.confidence,
                    source=record.source,
                    created_at=now,
                    updated_at=now,
                    expires_at=_str_to_datetime(record.expires_at),
                    memory_key=record.memory_key,
                    status=record.status,
                    lifecycle=record.lifecycle,
                    last_used_at=None,
                    write_policy=record.write_policy,
                    metadata_json=_encode_metadata(record.metadata),
                )
            )
            return record

    def list_memories(
        self,
        user_id: str,
        limit: int | None = None,
        active_only: bool = True,
    ) -> list[MemoryRecord]:
        now = _utc_now()
        with self._session() as db:
            stmt = select(MemoryModel).where(MemoryModel.user_id == user_id)

            if active_only:
                stmt = stmt.where(
                    MemoryModel.status == "active",
                    (MemoryModel.expires_at.is_(None)) | (MemoryModel.expires_at > now),
                )

            stmt = stmt.order_by(MemoryModel.updated_at.desc())

            if limit is not None:
                stmt = stmt.limit(limit)

            rows = db.scalars(stmt).all()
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
        scored_records: list[tuple[float, int, int, int, MemoryRecord]] = []

        for record in records:
            content_ratio = SequenceMatcher(None, query_text.lower(), record.content.lower()).ratio() if query_text else 0.0
            age_days = max((now - _parse_utc(record.updated_at)).total_seconds() / 86400.0, 0.0)
            recency_score = 1.0 / (1.0 + age_days)
            confidence_score = min(max(record.confidence, 0.0), 1.0)
            score = (0.55 * content_ratio) + (0.25 * confidence_score) + (0.20 * recency_score)
            type_priority = _TYPE_PRIORITY.get(record.type, 0)
            scope_priority = _SCOPE_PRIORITY.get(record.scope, 0)
            lifecycle_priority = _LIFECYCLE_PRIORITY.get(record.lifecycle, 0)
            scored_records.append((score, type_priority, scope_priority, lifecycle_priority, record))

        scored_records.sort(key=lambda item: (item[0], item[1], item[2], item[3], item[4].updated_at), reverse=True)
        return [record for _, _, _, _, record in scored_records[:limit]]

    def mark_memories_used(self, memory_ids: list[str]) -> None:
        if not memory_ids:
            return

        with self._session() as db:
            db.execute(
                update(MemoryModel).where(MemoryModel.id.in_(memory_ids)).values(
                    last_used_at=_utc_now(),
                )
            )

    def update_memory(
        self,
        memory_id: str,
        *,
        content: str | None = None,
        confidence: float | None = None,
        status: str | None = None,
        lifecycle: str | None = None,
        expires_at: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> MemoryRecord | None:
        with self._session() as db:
            stmt = select(MemoryModel).where(MemoryModel.id == memory_id)
            existing = db.scalar(stmt)
            if existing is None:
                return None

            updates: dict[str, Any] = {}
            if content is not None:
                normalized_content = normalize_text(content)
                updates["content"] = normalized_content
                updates["memory_key"] = "|".join((existing.type, existing.scope, normalized_content.lower()))
            if confidence is not None:
                updates["confidence"] = min(max(confidence, 0.0), 1.0)
            if status is not None:
                updates["status"] = status
            if lifecycle is not None:
                updates["lifecycle"] = lifecycle
            if expires_at is not None:
                updates["expires_at"] = _str_to_datetime(expires_at)
            if metadata is not None:
                updates["metadata_json"] = _encode_metadata(metadata)

            if updates:
                updates["updated_at"] = _utc_now()
                db.execute(
                    update(MemoryModel).where(MemoryModel.id == memory_id).values(**updates)
                )
                row = db.scalar(select(MemoryModel).where(MemoryModel.id == memory_id))
                return self._row_to_record(row) if row else None

            return self._row_to_record(existing)

    def delete_memory(self, memory_id: str) -> bool:
        with self._session() as db:
            stmt = delete(MemoryModel).where(MemoryModel.id == memory_id)
            result = db.execute(stmt)
            return (result.rowcount or 0) > 0

    def clear_user_memories(self, user_id: str) -> int:
        with self._session() as db:
            stmt = delete(MemoryModel).where(MemoryModel.user_id == user_id)
            result = db.execute(stmt)
            return int(result.rowcount or 0)
