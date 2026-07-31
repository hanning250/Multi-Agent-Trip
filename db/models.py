"""数据库模型定义模块。

三张原有表：chat_sessions / chat_messages / memories
Phase 2 新增：
  * session_summaries        — L2 会话滚动摘要（每 N 轮自动生成，MySQL 持久化）
  * memory_usage_logs        — 记忆使用日志（衰减算法/效果分析用；Phase 5 启用）
"""

from __future__ import annotations

from sqlalchemy import Column, String, Text, Float, DateTime, ForeignKey, Index, BigInteger
from sqlalchemy.orm import relationship

from db.base import Base


class ChatSession(Base):
    __tablename__ = "chat_sessions"

    id = Column(String(64), primary_key=True, index=True)
    user_id = Column(String(64), nullable=False, index=True)
    title = Column(String(255), nullable=False)
    created_at = Column(DateTime, nullable=False)
    updated_at = Column(DateTime, nullable=False)

    messages = relationship("ChatMessage", back_populates="session", cascade="all, delete-orphan")
    summaries = relationship("SessionSummary", back_populates="session", cascade="all, delete-orphan")

    __table_args__ = (
        Index("idx_chat_sessions_user_updated", "user_id", "updated_at"),
    )


class ChatMessage(Base):
    __tablename__ = "chat_messages"

    id = Column(String(64), primary_key=True, index=True)
    session_id = Column(String(64), ForeignKey("chat_sessions.id"), nullable=False, index=True)
    role = Column(String(16), nullable=False)
    content = Column(Text, nullable=False)
    created_at = Column(DateTime, nullable=False)

    session = relationship("ChatSession", back_populates="messages")

    __table_args__ = (
        Index("idx_chat_messages_session_created", "session_id", "created_at"),
    )


class Memory(Base):
    __tablename__ = "memories"

    id = Column(String(64), primary_key=True, index=True)
    user_id = Column(String(64), nullable=False, index=True)
    type = Column(String(32), nullable=False)
    scope = Column(String(32), nullable=False)
    content = Column(Text, nullable=False)
    confidence = Column(Float, nullable=False)
    source = Column(String(64), nullable=False)
    memory_key = Column(String(255))
    status = Column(String(16), nullable=False, default="active")
    lifecycle = Column(String(32), nullable=False, default="long_term")
    last_used_at = Column(DateTime)
    write_policy = Column(String(16), nullable=False, default="auto")
    metadata_json = Column(Text, nullable=False, default="{}")
    created_at = Column(DateTime, nullable=False)
    updated_at = Column(DateTime, nullable=False)
    expires_at = Column(DateTime)

    usage_logs = relationship("MemoryUsageLog", back_populates="memory", cascade="all, delete-orphan")

    __table_args__ = (
        Index("idx_memories_user_updated", "user_id", "updated_at"),
        Index("idx_memories_user_type_scope", "user_id", "type", "scope"),
        Index("idx_memories_user_status", "user_id", "status", "updated_at"),
    )


# ==============================================================================
# Phase 2 新增：L2 会话滚动摘要
# ==============================================================================
class SessionSummary(Base):
    """L2 滚动会话摘要记录。

    当单会话消息量超过 l2_summary_trigger_turns（默认 10）且
    上次摘要后又新增 >= 10 轮时，异步 LLM 生成一条摘要。
    ``covered_msg_ids`` 用 JSON 数组记录被覆盖的 chat_messages.id，
    保证下一轮摘要生成时不会重复覆盖相同消息段。
    """
    __tablename__ = "session_summaries"

    id = Column(String(64), primary_key=True)
    session_id = Column(String(64), ForeignKey("chat_sessions.id"), nullable=False, index=True)
    user_id = Column(String(64), nullable=False, index=True)
    summary_text = Column(Text, nullable=False)
    covered_msg_count = Column(Float, nullable=False, default=0)   # 用 Float 兼容无小数的 count（历史原因保留）
    covered_msg_ids = Column(Text, nullable=False, default="[]")   # JSON 数组：被摘要覆盖的消息 ID 列表
    model_name = Column(String(128))                                 # 生成摘要的 LLM 模型名
    created_at = Column(DateTime, nullable=False)
    updated_at = Column(DateTime, nullable=False)

    session = relationship("ChatSession", back_populates="summaries")

    __table_args__ = (
        Index("idx_sum_session_created", "session_id", "created_at"),
        Index("idx_sum_user_updated", "user_id", "updated_at"),
    )


# ==============================================================================
# Phase 2 预留（Phase 5 生命周期治理启用）：记忆使用日志
# ==============================================================================
class MemoryUsageLog(Base):
    """每次记忆命中时异步写入的审计日志，用于：
    * 未使用 N 天后自动衰减置信度（run_retention_job）
    * 离线分析召回效果（哪些记忆常被引用 / 哪些是噪音）
    """
    __tablename__ = "memory_usage_logs"

    id = Column(BigInteger, primary_key=True, autoincrement=True)
    memory_id = Column(String(64), ForeignKey("memories.id"), nullable=False, index=True)
    user_id = Column(String(64), nullable=False, index=True)
    session_id = Column(String(64), index=True)
    query_text = Column(Text)
    used_at = Column(DateTime, nullable=False)

    memory = relationship("Memory", back_populates="usage_logs")

    __table_args__ = (
        Index("idx_usage_memory_used", "memory_id", "used_at"),
        Index("idx_usage_user_used", "user_id", "used_at"),
    )
