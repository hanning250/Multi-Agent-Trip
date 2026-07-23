from __future__ import annotations

import json
import re
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import cast
from uuid import uuid4

from conversation.types import ConversationMessage, ConversationRecord, ConversationRole, ConversationSummary
from utils.path_tool import get_abs_path

DEFAULT_CONVERSATION_DIR = get_abs_path("data/conversations")
_UTC_FORMAT = "%Y-%m-%dT%H:%M:%SZ"
_SAFE_SESSION_RE = re.compile(r"[^a-zA-Z0-9_.-]")


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime(_UTC_FORMAT)


def _safe_session_id(session_id: str) -> str:
    return _SAFE_SESSION_RE.sub("_", session_id.strip())


def _message_from_dict(data: dict[str, str]) -> ConversationMessage:
    return ConversationMessage(
        id=data["id"],
        role=cast(ConversationRole, data["role"]),
        content=data["content"],
        created_at=data["created_at"],
    )


class JsonConversationStore:
    def __init__(self, base_dir: str | None = None):
        self.base_dir = Path(base_dir or DEFAULT_CONVERSATION_DIR)
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def _conversation_path(self, session_id: str) -> Path:
        return self.base_dir / f"{_safe_session_id(session_id)}.json"

    def _record_from_dict(self, data: dict[str, object]) -> ConversationRecord:
        messages = [
            _message_from_dict(message)
            for message in data.get("messages", [])
            if isinstance(message, dict)
        ]
        return ConversationRecord(
            session_id=str(data["session_id"]),
            user_id=str(data["user_id"]),
            title=str(data.get("title") or data["session_id"]),
            created_at=str(data["created_at"]),
            updated_at=str(data["updated_at"]),
            messages=messages,
        )

    def get(self, session_id: str, user_id: str) -> ConversationRecord | None:
        path = self._conversation_path(session_id)
        if not path.exists():
            return None

        data = json.loads(path.read_text(encoding="utf-8"))
        record = self._record_from_dict(data)
        if record.user_id != user_id:
            return None
        return record

    def save(self, record: ConversationRecord) -> ConversationRecord:
        path = self._conversation_path(record.session_id)
        path.write_text(
            json.dumps(asdict(record), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return record

    def append_messages(
        self,
        user_id: str,
        session_id: str,
        messages: list[tuple[ConversationRole, str]],
    ) -> ConversationRecord:
        now = _utc_now()
        existing = self.get(session_id=session_id, user_id=user_id)
        existing_messages = existing.messages if existing else []
        next_messages = [
            *existing_messages,
            *[
                ConversationMessage(
                    id=uuid4().hex,
                    role=role,
                    content=content,
                    created_at=now,
                )
                for role, content in messages
                if content.strip()
            ],
        ]
        record = ConversationRecord(
            session_id=session_id,
            user_id=user_id,
            title=existing.title if existing else session_id,
            created_at=existing.created_at if existing else now,
            updated_at=now,
            messages=next_messages,
        )
        return self.save(record)

    def list(self, user_id: str) -> list[ConversationSummary]:
        summaries: list[ConversationSummary] = []
        for path in self.base_dir.glob("*.json"):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                record = self._record_from_dict(data)
            except (OSError, json.JSONDecodeError, KeyError, TypeError):
                continue

            if record.user_id != user_id:
                continue

            summaries.append(
                ConversationSummary(
                    session_id=record.session_id,
                    user_id=record.user_id,
                    title=record.title,
                    created_at=record.created_at,
                    updated_at=record.updated_at,
                    message_count=len(record.messages),
                )
            )

        summaries.sort(key=lambda item: item.updated_at, reverse=True)
        return summaries

    def delete(self, session_id: str, user_id: str) -> bool:
        record = self.get(session_id=session_id, user_id=user_id)
        if not record:
            return False

        path = self._conversation_path(session_id)
        if not path.exists():
            return False

        path.unlink()
        return True