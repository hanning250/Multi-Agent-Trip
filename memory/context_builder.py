"""记忆上下文格式化模块。

本模块提供 :func:`format_memory_context` 函数，用于把检索到的一组
:class:`~memory.types.MemoryRecord` 拼接成一段自然语言中文文本，
这段文本可以直接追加到 LLM 的系统提示词（System Prompt）末尾，
让大模型在回答时参考用户的历史偏好。

格式化后的文本示例::

    以下是与当前用户相关的长期记忆，仅在与当前问题相关时使用：
    1. [preference, scope=travel, confidence=0.90] 用户喜欢爬山
    2. [constraint, scope=travel, confidence=0.88] 用户带小孩出行
    如果用户当前表达与历史记忆冲突，以用户当前表达为准。
"""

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
    """把记忆记录列表格式化成可追加到系统提示词的中文自然语言段落。

    格式约定：

    * 如果 ``records`` 为空 → 返回空字符串（调用方直接拼接到 prompt 即可，不会多出空行）。
    * 开头一行做总说明，提醒 LLM：「仅在与当前问题相关时使用」——避免模型硬套不相关的记忆。
    * 每条记忆按序号列出，前缀包含 ``[type, scope=xxx, confidence=0.xx]`` 元信息，
      让 LLM 知道这条记忆的类型、适用范围和可信度，辅助它做更准确的引用。
    * 末尾一行兜底：「如果用户当前表达与历史记忆冲突，以用户当前表达为准」——
      防止模型死守旧记忆、忽略用户最新说的话。

    :param records: 检索得到的记忆记录序列（可以是 list、tuple 等）。
    :return: 格式化后的多行字符串；无记忆时返回 ``""``。
    """
    # 空列表直接返回空串，上层拼 prompt 时不会出现多余的段落
    if not records:
        return ""

    lines = [
        "以下是与当前用户相关的长期记忆，仅在与当前问题相关时使用：",
        "使用优先级：用户当前明确表达 > 本次/近期旅行约束 > 长期偏好/避雷 > 用户画像 > 旅行经历。",
    ]

    # 用 enumerate 从 1 开始给每条记忆编号
    for index, record in enumerate(records, start=1):
        type_label = _TYPE_LABELS.get(record.type, record.type)
        scope_label = _SCOPE_LABELS.get(record.scope, record.scope)
        lifecycle_label = _LIFECYCLE_LABELS.get(record.lifecycle, record.lifecycle)
        expires_text = f"，过期时间={record.expires_at}" if record.expires_at else ""
        lines.append(
            f"{index}. [{type_label}｜作用域={scope_label}｜生命周期={lifecycle_label}｜置信度={record.confidence:.2f}{expires_text}] {record.content}"
        )

    # 末尾：冲突解决原则（以用户当次表达为准，这是 agent 安全的重要兜底）
    lines.append("如果用户当前表达与历史记忆冲突，必须以用户当前表达为准；不要为了使用记忆而强行引用。")
    return "\n".join(lines)
