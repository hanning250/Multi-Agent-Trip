"""Supervisor StateGraph compilation and SSE stream adapter."""

from __future__ import annotations

import json
import logging
import uuid
from collections.abc import Iterator
from typing import Any

from langgraph.graph import END, StateGraph

from agent.experts.itinerary import run_itinerary
from agent.experts.preference import run_preference
from agent.experts.traffic_weather import run_traffic_weather
from agent.experts.writer import run_writer
from agent.supervisor.header import header_node
from agent.supervisor.routing import ROUTE_MAP, route_next
from agent.supervisor.state import TripState
_logger = logging.getLogger(__name__)

_EXPERT_NODES = frozenset({"preference", "traffic_weather", "itinerary", "writer"})

# Stand-in session when db unavailable but memory_context is already in state.
_NULL_DB = object()


def _merge_agent_trace(state: TripState, update: dict[str, Any]) -> dict[str, Any]:
    """Append agent_trace entries instead of replacing the list."""
    new_entries = update.pop("agent_trace", None) or []
    if new_entries:
        existing = list(state.get("agent_trace") or [])
        existing.extend(new_entries)
        update["agent_trace"] = existing
    return update


def _find_dispatch_step(plan_steps: list[dict[str, Any]] | None, assignee: str) -> dict[str, str]:
    steps = plan_steps or []
    for step in steps:
        if step.get("assignee") == assignee:
            return {
                "step_id": str(step.get("id") or assignee),
                "goal": str(step.get("goal") or ""),
            }
    return {"step_id": assignee, "goal": ""}


def _preference_without_db(state: TripState) -> dict[str, Any]:
    """Degraded preference path when db is unavailable (uses state memory_context only)."""
    memory_context = (state.get("memory_context") or "").strip()
    return {
        "prefs": state.get("prefs") or {"items": [], "notes": ""},
        "compressed_context": state.get("compressed_context") or memory_context,
        "agent_trace": [{
            "assignee": "preference",
            "summary": f"degraded db=no, context_chars={len(memory_context)}",
        }],
    }


def _make_preference_node(db: Any, memory_service: Any | None):
    def preference_node(state: TripState) -> dict[str, Any]:
        effective_db = db
        if effective_db is None and (state.get("memory_context") or "").strip():
            effective_db = _NULL_DB  # type: ignore[assignment]
        if effective_db is not None:
            try:
                result = run_preference(state, db=effective_db, memory_service=memory_service)  # type: ignore[arg-type]
            except Exception as exc:
                _logger.exception("[Preference] run failed, degrading: %s", exc)
                result = _preference_without_db(state)
        else:
            result = _preference_without_db(state)
        return _merge_agent_trace(state, result)

    return preference_node


def _traffic_weather_node(state: TripState) -> dict[str, Any]:
    result = run_traffic_weather(state)
    return _merge_agent_trace(state, result)


def _itinerary_node(state: TripState) -> dict[str, Any]:
    result = run_itinerary(state)
    return _merge_agent_trace(state, result)


def _writer_node(state: TripState) -> dict[str, Any]:
    result = run_writer(state)
    return _merge_agent_trace(state, result)


def _ask_user_node(state: TripState) -> dict[str, Any]:
    question = (state.get("ask_user_question") or "").strip()
    if not question:
        question = "请补充更多信息以便继续规划。"
    return {
        "ask_user_question": question,
        "agent_trace": [{
            "assignee": "ask_user",
            "summary": f"question_chars={len(question)}",
        }],
    }


def _header_wrapper(state: TripState) -> dict[str, Any]:
    result = header_node(state)
    return _merge_agent_trace(state, result)


def build_supervisor_graph(*, checkpointer: Any, db: Any = None, memory_service: Any = None):
    """Compile serial supervisor StateGraph with Redis checkpointer."""
    graph = StateGraph(TripState)

    graph.add_node("header", _header_wrapper)
    graph.add_node("preference", _make_preference_node(db, memory_service))
    graph.add_node("traffic_weather", _traffic_weather_node)
    graph.add_node("itinerary", _itinerary_node)
    graph.add_node("writer", _writer_node)
    graph.add_node("ask_user", _ask_user_node)

    graph.set_entry_point("header")

    path_map = {**ROUTE_MAP, "__end__": END}
    graph.add_conditional_edges("header", route_next, path_map)

    graph.add_edge("preference", "header")
    graph.add_edge("traffic_weather", "header")
    graph.add_edge("itinerary", "header")
    graph.add_edge("writer", END)
    graph.add_edge("ask_user", END)

    return graph.compile(checkpointer=checkpointer)


def _events_from_node_update(
    node_name: str,
    update: dict[str, Any],
    *,
    prior_state: TripState,
) -> list[dict[str, Any]]:
    """Translate a graph node update into product SSE-oriented events."""
    events: list[dict[str, Any]] = []

    if node_name == "header":
        plan_steps = update.get("plan_steps") or prior_state.get("plan_steps") or []
        events.append({
            "event": "supervisor_plan",
            "data": {"plan_steps": plan_steps},
        })
        next_val = update.get("next") or prior_state.get("next") or ""
        if next_val in _EXPERT_NODES:
            dispatch = _find_dispatch_step(plan_steps, str(next_val))
            events.append({
                "event": "agent_dispatch",
                "data": {
                    "assignee": next_val,
                    "step_id": dispatch["step_id"],
                    "goal": dispatch["goal"],
                },
            })
        elif str(next_val) in {"end", "__end__"}:
            trace = update.get("agent_trace") or []
            last = trace[-1] if isinstance(trace, list) and trace else {}
            summary = str(last.get("summary") or "") if isinstance(last, dict) else ""
            if "loop_limit" in summary:
                events.append({
                    "event": "token",
                    "data": {
                        "content": "规划步骤过多，已停止本轮调度。请简化需求后重试。\n",
                    },
                })
        return events

    if node_name in ("preference", "traffic_weather", "itinerary"):
        trace = update.get("agent_trace") or []
        summary = ""
        if trace:
            last = trace[-1] if isinstance(trace, list) else trace
            if isinstance(last, dict):
                summary = str(last.get("summary") or "")
        events.append({
            "event": "agent_done",
            "data": {"assignee": node_name, "summary": summary},
        })
        for tool_evt in update.get("tool_events") or []:
            if isinstance(tool_evt, dict):
                events.append({"event": "tool_status", "data": dict(tool_evt)})
        return events

    if node_name == "writer":
        trace = update.get("agent_trace") or []
        summary = ""
        if trace:
            last = trace[-1]
            if isinstance(last, dict):
                summary = str(last.get("summary") or "")
        writer_data: dict[str, Any] = {"assignee": "writer", "summary": summary}
        explain = update.get("explain")
        if isinstance(explain, dict):
            writer_data["explain"] = explain
        events.append({
            "event": "agent_done",
            "data": writer_data,
        })
        final_answer = str(update.get("final_answer") or "").strip()
        if final_answer:
            events.append({
                "event": "token",
                "data": {"content": final_answer + "\n"},
            })
        return events

    if node_name == "ask_user":
        question = str(
            update.get("ask_user_question")
            or prior_state.get("ask_user_question")
            or ""
        ).strip()
        events.append({
            "event": "ask_user",
            "data": {"question": question},
        })
        if question:
            events.append({
                "event": "token",
                "data": {"content": question + "\n"},
            })
        return events

    return events


def stream_supervisor_events(
    graph: Any,
    *,
    initial_state: TripState,
    config: dict[str, Any],
) -> Iterator[dict[str, Any]]:
    """Walk graph stream and yield {event, data} dicts for SSE."""
    accumulated: TripState = dict(initial_state)

    for chunk in graph.stream(initial_state, config=config, stream_mode="updates"):
        if not isinstance(chunk, dict):
            continue
        for node_name, update in chunk.items():
            if not isinstance(update, dict):
                continue
            _logger.info("[Supervisor] node=%s keys=%s", node_name, list(update.keys()))
            events = _events_from_node_update(node_name, update, prior_state=accumulated)
            for evt in events:
                yield evt
            accumulated = {**accumulated, **update}


def parse_thread_identity(thread_id: str) -> tuple[str, str]:
    """Split ``user_id:session_id`` thread_id."""
    if ":" in thread_id:
        user_id, session_id = thread_id.split(":", 1)
        return user_id or "local-user", session_id or thread_id
    return "local-user", thread_id


def build_initial_state(
    *,
    query: str,
    thread_id: str,
    memory_context: str = "",
    user_id: str = "",
    session_id: str = "",
) -> TripState:
    """Construct TripState for a new supervisor turn."""
    if not user_id or not session_id:
        parsed_user, parsed_session = parse_thread_identity(thread_id)
        user_id = user_id or parsed_user
        session_id = session_id or parsed_session

    return TripState(
        user_query=query,
        session_id=session_id,
        user_id=user_id,
        thread_id=thread_id,
        memory_context=memory_context or "",
        plan_steps=[],
        next="",
        prefs={},
        facts={},
        itinerary={},
        agent_trace=[],
        header_visits=0,
    )


def make_run_config(thread_id: str) -> dict[str, Any]:
    trace_id = uuid.uuid4().hex[:12]
    return {
        "configurable": {
            "thread_id": thread_id,
            "trace_id": trace_id,
        }
    }
