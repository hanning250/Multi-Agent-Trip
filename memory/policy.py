from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Iterable

from memory.types import MemoryCandidate

GENERIC_NOISE_MARKERS = (
    "谢谢",
    "好的",
    "明白",
    "可以",
    "行",
    "没问题",
    "懂了",
)

TEMPORARY_MARKERS = (
    "这次",
    "本次",
    "这趟",
    "这回",
    "这段时间",
    "最近",
)


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def normalize_text(text: str) -> str:
    return " ".join(text.strip().split())


def should_store_candidate(candidate: MemoryCandidate) -> bool:
    content = normalize_text(candidate.content)
    if len(content) < 4:
        return False

    if content in GENERIC_NOISE_MARKERS:
        return False

    return candidate.confidence >= 0.55


def apply_retention_policy(candidate: MemoryCandidate) -> MemoryCandidate:
    content = normalize_text(candidate.content)
    expires_at = candidate.expires_at

    if expires_at is None and (
        candidate.type == "trip_history"
        or any(marker in content for marker in TEMPORARY_MARKERS)
    ):
        expires_at = (_utc_now() + timedelta(days=180)).strftime("%Y-%m-%dT%H:%M:%SZ")

    return MemoryCandidate(
        type=candidate.type,
        scope=candidate.scope,
        content=content,
        confidence=min(max(candidate.confidence, 0.0), 1.0),
        source=candidate.source,
        expires_at=expires_at,
    )


def dedupe_candidate_key(candidate: MemoryCandidate) -> tuple[str, str, str]:
    return (candidate.type, candidate.scope, normalize_text(candidate.content))


def compact_candidates(candidates: Iterable[MemoryCandidate]) -> list[MemoryCandidate]:
    seen: set[tuple[str, str, str]] = set()
    compacted: list[MemoryCandidate] = []

    for candidate in candidates:
        normalized = apply_retention_policy(candidate)
        if not should_store_candidate(normalized):
            continue

        key = dedupe_candidate_key(normalized)
        if key in seen:
            continue

        seen.add(key)
        compacted.append(normalized)

    return compacted