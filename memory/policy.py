"""记忆处理策略函数集合模块。"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Iterable

from memory.types import MemoryCandidate, MemoryLifecycle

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

SENSITIVE_MARKERS = (
    "身份证",
    "身份证号",
    "银行卡",
    "手机号",
    "电话号码",
    "电话",
    "密码",
    "验证码",
    "token",
    "api key",
    "API Key",
    "密钥",
)

CONFIRM_REQUIRED_TYPES = {"profile"}
CONFIRM_CONFIDENCE_THRESHOLD = 0.85


def _utc_now() -> datetime:
    """获取当前带 UTC 时区的 datetime 对象。"""
    return datetime.now(timezone.utc)


def build_memory_key(candidate: MemoryCandidate) -> str:
    """生成稳定的记忆键，用于去重、治理和后续编辑定位。"""
    return "|".join((candidate.type, candidate.scope, normalize_text(candidate.content).lower()))


def normalize_text(text: str) -> str:
    """把文本里的所有空白符压缩成单个空格，并去掉首尾空白。"""
    return " ".join(text.strip().split())


def should_store_candidate(candidate: MemoryCandidate) -> bool:
    """判断一条候选记忆是否值得被持久化存储。"""
    content = normalize_text(candidate.content)
    if len(content) < 4:
        return False

    if content in GENERIC_NOISE_MARKERS:
        return False

    return candidate.confidence >= 0.55


def _infer_lifecycle(candidate: MemoryCandidate) -> MemoryLifecycle:
    """根据类型、作用域和内容推断记忆生命周期。"""
    content = normalize_text(candidate.content)
    if candidate.scope == "trip" or candidate.type in {"trip_history", "episodic"}:
        return "single_trip"
    if any(marker in content for marker in TEMPORARY_MARKERS):
        return "temporary"
    return "long_term"


def apply_write_policy(candidate: MemoryCandidate) -> MemoryCandidate | None:
    """决定候选记忆的写入方式。"""
    content = normalize_text(candidate.content)
    if any(marker in content for marker in SENSITIVE_MARKERS):
        return None

    write_policy = "auto"
    status = "active"
    if candidate.type in CONFIRM_REQUIRED_TYPES and candidate.confidence < CONFIRM_CONFIDENCE_THRESHOLD:
        write_policy = "confirm"
        status = "paused"

    return MemoryCandidate(
        type=candidate.type,
        scope=candidate.scope,
        content=content,
        confidence=candidate.confidence,
        source=candidate.source,
        expires_at=candidate.expires_at,
        memory_key=candidate.memory_key or build_memory_key(candidate),
        status=status,
        lifecycle=candidate.lifecycle,
        write_policy=write_policy,
        metadata={**candidate.metadata, "governance": write_policy},
    )


def apply_retention_policy(candidate: MemoryCandidate) -> MemoryCandidate:
    """对候选记忆应用保留策略：设置过期时间 + 归一化置信度。"""
    content = normalize_text(candidate.content)
    expires_at = candidate.expires_at
    lifecycle = _infer_lifecycle(candidate)

    if expires_at is None and (
        candidate.type in {"trip_history", "episodic"}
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
        memory_key=candidate.memory_key or build_memory_key(candidate),
        status=candidate.status,
        lifecycle=lifecycle,
        write_policy=candidate.write_policy,
        metadata={**candidate.metadata, "lifecycle": lifecycle},
    )


def dedupe_candidate_key(candidate: MemoryCandidate) -> tuple[str, str, str]:
    """生成候选记忆的去重键。"""
    return (candidate.type, candidate.scope, normalize_text(candidate.content))


def compact_candidates(candidates: Iterable[MemoryCandidate]) -> list[MemoryCandidate]:
    """候选记忆的存储前总流水线：策略应用 → 过滤 → 去重。"""
    seen: set[tuple[str, str, str]] = set()
    compacted: list[MemoryCandidate] = []

    for candidate in candidates:
        normalized = apply_retention_policy(candidate)
        governed = apply_write_policy(normalized)
        if governed is None:
            continue
        if not should_store_candidate(governed):
            continue

        key = dedupe_candidate_key(governed)
        if key in seen:
            continue

        seen.add(key)
        compacted.append(governed)

    return compacted
