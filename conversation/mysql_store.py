from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import cast
from uuid import uuid4

from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from conversation.types import ConversationMessage, ConversationRecord, ConversationRole, ConversationSummary
from db.base import session_scope
from db.models import ChatMessage, ChatSession


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _datetime_to_str(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def _str_to_datetime(s: str) -> datetime:
    return datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)


class MySQLConversationStore:
    def __init__(self, db: Session | None = None):
        self._db = db

    @contextmanager
    def _session(self) -> Iterator[Session]:
        if self._db is not None:
            try:
                yield self._db
                self._db.commit()
            except Exception:
                self._db.rollback()
                raise
            return

        with session_scope() as db:
            yield db

    def get(self, session_id: str, user_id: str) -> ConversationRecord | None:
        with self._session() as db:
            stmt = select(ChatSession).where(
                ChatSession.id == session_id,
                ChatSession.user_id == user_id,
            )
            session = db.scalar(stmt)
            if not session:
                return None

            messages_stmt = select(ChatMessage).where(
                ChatMessage.session_id == session_id
            ).order_by(ChatMessage.created_at)
            messages = db.scalars(messages_stmt).all()

            return ConversationRecord(
                session_id=session.id,
                user_id=session.user_id,
                title=session.title,
                created_at=_datetime_to_str(session.created_at),
                updated_at=_datetime_to_str(session.updated_at),
                messages=[
                    ConversationMessage(
                        id=message.id,
                        role=cast(ConversationRole, message.role),
                        content=message.content,
                        created_at=_datetime_to_str(message.created_at),
                    )
                    for message in messages
                ],
            )

    def save(self, record: ConversationRecord) -> ConversationRecord:
        with self._session() as db:
            existing_stmt = select(ChatSession).where(ChatSession.id == record.session_id)
            existing = db.scalar(existing_stmt)

            if existing:
                existing.title = record.title
                existing.updated_at = _str_to_datetime(record.updated_at)
            else:
                db.add(
                    ChatSession(
                        id=record.session_id,
                        user_id=record.user_id,
                        title=record.title,
                        created_at=_str_to_datetime(record.created_at),
                        updated_at=_str_to_datetime(record.updated_at),
                    )
                )

            for message in record.messages:
                msg_stmt = select(ChatMessage).where(ChatMessage.id == message.id)
                existing_msg = db.scalar(msg_stmt)
                if existing_msg:
                    continue
                db.add(
                    ChatMessage(
                        id=message.id,
                        session_id=record.session_id,
                        role=message.role,
                        content=message.content,
                        created_at=_str_to_datetime(message.created_at),
                    )
                )

            return record

    def append_messages(
        self,
        user_id: str,
        session_id: str,
        messages: list[tuple[ConversationRole, str]],
    ) -> ConversationRecord:
        now = _utc_now()
        now_str = _datetime_to_str(now)

        with self._session() as db:
            existing_stmt = select(ChatSession).where(
                ChatSession.id == session_id,
                ChatSession.user_id == user_id,
            )
            existing = db.scalar(existing_stmt)

            if existing:
                title = existing.title
                created_at = _datetime_to_str(existing.created_at)
                existing.updated_at = now
            else:
                title = session_id
                created_at = now_str
                db.add(
                    ChatSession(
                        id=session_id,
                        user_id=user_id,
                        title=title,
                        created_at=now,
                        updated_at=now,
                    )
                )

            new_messages: list[ConversationMessage] = []
            for role, content in messages:
                if not content.strip():
                    continue
                message_id = uuid4().hex
                db.add(
                    ChatMessage(
                        id=message_id,
                        session_id=session_id,
                        role=role,
                        content=content,
                        created_at=now,
                    )
                )
                new_messages.append(
                    ConversationMessage(
                        id=message_id,
                        role=role,
                        content=content,
                        created_at=now_str,
                    )
                )

            if existing:
                messages_stmt = select(ChatMessage).where(
                    ChatMessage.session_id == session_id
                ).order_by(ChatMessage.created_at)
                all_messages = db.scalars(messages_stmt).all()
                return ConversationRecord(
                    session_id=session_id,
                    user_id=user_id,
                    title=title,
                    created_at=created_at,
                    updated_at=now_str,
                    messages=[
                        ConversationMessage(
                            id=message.id,
                            role=cast(ConversationRole, message.role),
                            content=message.content,
                            created_at=_datetime_to_str(message.created_at),
                        )
                        for message in all_messages
                    ],
                )

            return ConversationRecord(
                session_id=session_id,
                user_id=user_id,
                title=title,
                created_at=created_at,
                updated_at=now_str,
                messages=new_messages,
            )

    def list(self, user_id: str) -> list[ConversationSummary]:
        with self._session() as db:
            stmt = select(ChatSession).where(
                ChatSession.user_id == user_id
            ).order_by(ChatSession.updated_at.desc())
            sessions = db.scalars(stmt).all()

            summaries: list[ConversationSummary] = []
            for session in sessions:
                msg_count_stmt = select(func.count()).select_from(ChatMessage).where(
                    ChatMessage.session_id == session.id
                )
                msg_count = db.scalar(msg_count_stmt) or 0
                summaries.append(
                    ConversationSummary(
                        session_id=session.id,
                        user_id=session.user_id,
                        title=session.title,
                        created_at=_datetime_to_str(session.created_at),
                        updated_at=_datetime_to_str(session.updated_at),
                        message_count=msg_count,
                    )
                )

            return summaries

    def delete(self, session_id: str, user_id: str) -> bool:
        with self._session() as db:
            stmt = select(ChatSession).where(
                ChatSession.id == session_id,
                ChatSession.user_id == user_id,
            )
            session = db.scalar(stmt)
            if not session:
                return False

            db.execute(delete(ChatMessage).where(ChatMessage.session_id == session_id))
            db.execute(delete(ChatSession).where(ChatSession.id == session_id))
            return True