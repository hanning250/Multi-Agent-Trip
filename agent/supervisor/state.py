"""Shared LangGraph state for the multi-agent supervisor."""

from __future__ import annotations

from typing import Any, NotRequired, TypedDict


class TripState(TypedDict, total=False):
    """Supervisor graph state shared by Header and expert nodes."""

    user_query: str
    session_id: str
    user_id: str
    thread_id: str
    memory_context: str
    compressed_context: str | dict[str, Any]
    constraints: dict[str, Any]
    plan_steps: list[dict[str, Any]]
    next: str
    prefs: dict[str, Any]
    facts: dict[str, Any]
    itinerary: dict[str, Any]
    ask_user_question: str
    final_answer: str
    explain: dict[str, Any]
    agent_trace: list[dict[str, Any]]
    header_visits: int
    messages: NotRequired[list[Any]]
