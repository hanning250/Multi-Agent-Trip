"""记忆模块的数据类型定义模块。

Phase 1: 原有 L3 memories.* 数据类型
Phase 2: 新增 L1 / L2 / WorkingMemory 数据类型（SessionTurn, SessionSummary, WorkingMemory）
"""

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

MemoryLayer: TypeAlias = Literal["short_term", "summary", "long_term"]


# ======================================================================
# L3 原有类型（保持兼容）
# ======================================================================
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


# ======================================================================
# Phase 2 新增：L1 短期记忆 会话轮次
# ======================================================================
@dataclass(frozen=True)
class SessionTurn:
    """L1 Redis 中记录的「一轮对话」（user + assistant 一对消息）。

    在 Redis List 中按顺序存放：每 append 一次 = 一轮
    当窗口达到 l1_turns_window（默认 20）时，触发 L2 摘要生成，
    摘要完成后由 orchestrator 负责对 L1 做 trim（保留未被摘要覆盖的最近轮次）。
    """
    turn_index: int                       # 自增轮次序号（从 1 开始，每轮+1）
    user_message: str                     # 用户这轮说的
    assistant_message: str                # 助手这轮的回复
    tool_calls: str | None = None         # 工具调用 JSON 字符串（可选，调试用）
    created_at: str | None = None         # ISO 时间串


# ======================================================================
# Phase 2 新增：L2 滚动摘要
# ======================================================================
@dataclass(frozen=True)
class SessionSummary:
    """L2 session_summaries 表对应的业务对象。"""
    id: str
    session_id: str
    user_id: str
    summary_text: str                     # LLM 生成的摘要正文
    covered_msg_count: int                # 被该摘要覆盖的消息数量（含 user + assistant）
    covered_msg_ids: list[str] = field(default_factory=list)
    model_name: str | None = None         # 生成摘要的 LLM
    created_at: str | None = None
    updated_at: str | None = None


# ======================================================================
# Phase 2 新增：编排层聚合结果（给 Agent 喂入系统 Prompt 用）
# ======================================================================
@dataclass
class WorkingMemory:
    """三层检索合并后返回给 Agent 的「工作记忆」聚合结构。

    编排层返回的是一个"扁平的字符串 prompt 片段"，方便直接拼进系统提示词。
    同时保留结构化数据，供 API 调试面板展示。
    """
    l1_turns: list[SessionTurn] = field(default_factory=list)                 # L1 最近 N 轮
    l2_summaries: list[SessionSummary] = field(default_factory=list)         # L2 历史摘要
    l3_memories: list[MemoryRecord] = field(default_factory=list)            # L3 语义召回

    # 调试元数据
    l1_count: int = 0
    l2_count: int = 0
    l3_count: int = 0

    # 最终拼装好的 prompt 片段（由 orchestrator 拼装）
    prompt_fragment: str = ""

    def to_debug_dict(self) -> dict[str, Any]:
        return {
            "l1_count": self.l1_count,
            "l2_count": self.l2_count,
            "l3_count": self.l3_count,
            "l1_turns": [t.__dict__ for t in self.l1_turns],
            "l2_summaries": [s.__dict__ for s in self.l2_summaries],
            "l3_memories": [m.__dict__ for m in self.l3_memories],
            "prompt_fragment": self.prompt_fragment,
        }
