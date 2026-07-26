"""记忆模块的数据类型定义模块。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, TypeAlias

MemoryType: TypeAlias = Literal[
    "preference",
    "constraint",
    "profile",
    "dislike",
    "trip_history",
    "episodic",
]

MemoryStatus: TypeAlias = Literal["active", "paused", "archived"]

MemoryLifecycle: TypeAlias = Literal["long_term", "temporary", "single_trip"]

MemoryWritePolicy: TypeAlias = Literal["auto", "confirm", "skip"]

MemoryScope: TypeAlias = Literal["global", "travel", "city", "trip"]


@dataclass(frozen=True)
class MemoryRecord:
    """已存储的记忆记录（数据库行对应的业务对象）。"""

    id: str
    user_id: str
    type: MemoryType
    scope: MemoryScope
    content: str
    confidence: float
    source: str
    created_at: str
    updated_at: str
    expires_at: str | None = None
    memory_key: str | None = None
    status: MemoryStatus = "active"
    lifecycle: MemoryLifecycle = "long_term"
    last_used_at: str | None = None
    write_policy: MemoryWritePolicy = "auto"
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class MemoryCandidate:
    """待存储的记忆候选（还没入库，只有提取阶段的关键字段）。"""

    type: MemoryType
    scope: MemoryScope
    content: str
    confidence: float
    source: str = "conversation"
    expires_at: str | None = None
    memory_key: str | None = None
    status: MemoryStatus = "active"
    lifecycle: MemoryLifecycle = "long_term"
    write_policy: MemoryWritePolicy = "auto"
    metadata: dict[str, Any] = field(default_factory=dict)
