"""记忆上下文格式化模块。"""

from __future__ import annotations

from collections.abc import Sequence

from memory.types import MemoryRecord


_TYPE_LABELS = {
    "profile": "用户画像",
    "preference": "长期偏好",
    "dislike": "避雷偏好",
    "constraint": "约束条件",
    "episodic": "旅行经历",
    "trip_history": "旅行经历",
}

_SCOPE_LABELS = {
    "trip": "本次/近期旅行",
    "city": "城市相关",
    "travel": "旅行场景",
    "global": "全局",
}

_LIFECYCLE_LABELS = {
    "long_term": "长期有效",
    "temporary": "近期有效",
    "single_trip": "单次旅行有效",
}


def format_memory_context(records: Sequence[MemoryRecord]) -> str:
    """把记忆记录列表格式化成可追加到系统提示词的中文自然语言段落。"""
    if not records:
        return ""

    lines = [
        "以下是与当前用户相关的长期记忆，仅在与当前问题相关时使用：",
        "使用优先级：用户当前明确表达 > 本次/近期旅行约束 > 长期偏好/避雷 > 用户画像 > 旅行经历。",
    ]

    for index, record in enumerate(records, start=1):
        type_label = _TYPE_LABELS.get(record.type, record.type)
        scope_label = _SCOPE_LABELS.get(record.scope, record.scope)
        lifecycle_label = _LIFECYCLE_LABELS.get(record.lifecycle, record.lifecycle)
        expires_text = f"，过期时间={record.expires_at}" if record.expires_at else ""
        lines.append(
            f"{index}. [{type_label}｜作用域={scope_label}｜生命周期={lifecycle_label}｜置信度={record.confidence:.2f}{expires_text}] {record.content}"
        )

    lines.append("如果用户当前表达与历史记忆冲突，必须以用户当前表达为准；不要为了使用记忆而强行引用。")
    return "\n".join(lines)
