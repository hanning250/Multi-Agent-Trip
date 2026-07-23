from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

MemoryType = Literal["preference", "constraint", "profile", "dislike", "trip_history"]
MemoryScope = Literal["global", "travel", "city", "trip"]


@dataclass(frozen=True)
class MemoryRecord:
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


@dataclass(frozen=True)
class MemoryCandidate:
    type: MemoryType
    scope: MemoryScope
    content: str
    confidence: float
    source: str = "conversation"
    expires_at: str | None = None