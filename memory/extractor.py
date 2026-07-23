from __future__ import annotations

import re
from memory.policy import compact_candidates, normalize_text
from memory.types import MemoryCandidate

_SENTENCE_SPLIT_RE = re.compile(r"[。！？!?；;，,\n]+")

_DISLIKE_MARKERS = ("不喜欢", "不要", "别", "讨厌", "避免", "不想")
_PREFERENCE_MARKERS = ("更喜欢", "喜欢", "偏好", "希望", "想要", "倾向")
_CONSTRAINT_MARKERS = (
    "预算",
    "带老人",
    "带小孩",
    "带孩子",
    "时间有限",
    "时间比较紧",
    "慢节奏",
    "别太赶",
    "不要太赶",
    "轻松一点",
    "舒适一点",
)
_PROFILE_MARKERS = ("我一般", "我通常", "我平时", "我经常", "我从", "我住在", "我是")
_HISTORY_MARKERS = ("上次", "之前去过", "去过", "玩过", "曾经去过", "已经去过")
_QUESTION_HINTS = ("吗", "？", "?", "能不能", "可以吗", "怎么", "为什么")


def _split_sentences(text: str) -> list[str]:
    pieces = [segment.strip(" \t\r\n，,。！？!?；;") for segment in _SENTENCE_SPLIT_RE.split(text)]
    return [piece for piece in pieces if piece]


def _looks_like_question(sentence: str) -> bool:
    return any(hint in sentence for hint in _QUESTION_HINTS)


def _to_user_facing_sentence(sentence: str) -> str:
    cleaned = normalize_text(sentence)
    if cleaned.startswith("我"):
        return "用户" + cleaned[1:]
    if cleaned.startswith("我们"):
        return "用户" + cleaned[2:]
    return f"用户{cleaned}"


def _classify_sentence(sentence: str) -> MemoryCandidate | None:
    if _looks_like_question(sentence):
        return None

    memory_markers = (
        *_DISLIKE_MARKERS,
        *_PREFERENCE_MARKERS,
        *_CONSTRAINT_MARKERS,
        *_PROFILE_MARKERS,
        *_HISTORY_MARKERS,
    )
    has_memory_marker = any(marker in sentence for marker in memory_markers)
    if len(sentence) < 4 or (len(sentence) < 6 and not has_memory_marker):
        return None

    content = _to_user_facing_sentence(sentence)

    if any(marker in sentence for marker in _DISLIKE_MARKERS):
        return MemoryCandidate(
            type="dislike",
            scope="travel",
            content=content,
            confidence=0.92,
            source="conversation",
        )

    if any(marker in sentence for marker in _CONSTRAINT_MARKERS):
        return MemoryCandidate(
            type="constraint",
            scope="travel",
            content=content,
            confidence=0.88,
            source="conversation",
        )

    if any(marker in sentence for marker in _PROFILE_MARKERS):
        return MemoryCandidate(
            type="profile",
            scope="global",
            content=content,
            confidence=0.83,
            source="conversation",
        )

    if any(marker in sentence for marker in _HISTORY_MARKERS):
        return MemoryCandidate(
            type="trip_history",
            scope="trip",
            content=content,
            confidence=0.78,
            source="conversation",
        )

    if any(marker in sentence for marker in _PREFERENCE_MARKERS):
        return MemoryCandidate(
            type="preference",
            scope="travel",
            content=content,
            confidence=0.9,
            source="conversation",
        )

    return None


def extract_memory_candidates(user_message: str, assistant_message: str | None = None) -> list[MemoryCandidate]:
    del assistant_message

    sentences = _split_sentences(normalize_text(user_message))
    candidates = [_classify_sentence(sentence) for sentence in sentences]
    return compact_candidates(candidate for candidate in candidates if candidate is not None)