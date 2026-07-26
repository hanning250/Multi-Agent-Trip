"""数据库模型定义模块。"""

from __future__ import annotations

from sqlalchemy import Column, String, Text, Float, DateTime, ForeignKey, Index, Boolean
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

    __table_args__ = (
        Index("idx_memories_user_updated", "user_id", "updated_at"),
        Index("idx_memories_user_type_scope", "user_id", "type", "scope"),
        Index("idx_memories_user_status", "user_id", "status", "updated_at"),
    )