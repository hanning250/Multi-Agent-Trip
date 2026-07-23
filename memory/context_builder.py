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
        # 开头：提示 LLM 下面是用户的长期记忆，且只在相关时使用
        "以下是与当前用户相关的长期记忆，仅在与当前问题相关时使用：",
    ]

    # 用 enumerate 从 1 开始给每条记忆编号
    for index, record in enumerate(records, start=1):
        # 每条记忆的格式：  序号. [类型, scope=作用域, confidence=置信度] 内容
        # confidence 用 :.2f 保留两位小数，方便 LLM 感知细微差异
        lines.append(
            f"{index}. [{record.type}, scope={record.scope}, confidence={record.confidence:.2f}] {record.content}"
        )

    # 末尾：冲突解决原则（以用户当次表达为准，这是 agent 安全的重要兜底）
    lines.append("如果用户当前表达与历史记忆冲突，以用户当前表达为准。")
    return "\n".join(lines)
