from __future__ import annotations

from conversation.store import JsonConversationStore
from conversation.types import ConversationRecord, ConversationRole, ConversationSummary


class ConversationService:
    def __init__(self, store: JsonConversationStore | None = None):
        self.store = store or JsonConversationStore()

    def append_turn(
        self,
        user_id: str,
        session_id: str,
        user_message: str,
        assistant_message: str | None,
    ) -> ConversationRecord:
        messages: list[tuple[ConversationRole, str]] = [("user", user_message)]
        if assistant_message:
            messages.append(("assistant", assistant_message))

        return self.store.append_messages(
            user_id=user_id,
            session_id=session_id,
            messages=messages,
        )

    def list_conversations(self, user_id: str) -> list[ConversationSummary]:
        return self.store.list(user_id=user_id)

    def get_conversation(self, user_id: str, session_id: str) -> ConversationRecord | None:
        return self.store.get(session_id=session_id, user_id=user_id)

    def delete_conversation(self, user_id: str, session_id: str) -> bool:
        return self.store.delete(session_id=session_id, user_id=user_id)