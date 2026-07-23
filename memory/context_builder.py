from __future__ import annotations

from collections.abc import Sequence

from memory.types import MemoryRecord


def format_memory_context(records: Sequence[MemoryRecord]) -> str:
    if not records:
        return ""

    lines = [
        "以下是与当前用户相关的长期记忆，仅在与当前问题相关时使用：",
    ]

    for index, record in enumerate(records, start=1):
        lines.append(
            f"{index}. [{record.type}, scope={record.scope}, confidence={record.confidence:.2f}] {record.content}"
        )

    lines.append("如果用户当前表达与历史记忆冲突，以用户当前表达为准。")
    return "\n".join(lines)