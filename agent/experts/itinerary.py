"""Itinerary ReAct expert: Amap MCP (P0 allowlist) or heuristic fallback."""

from __future__ import annotations

import json
import logging
import re
import uuid
from typing import Any

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, BaseMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool

from agent.mcp.amap import load_amap_tools_sync
from agent.supervisor.state import TripState
from agent.tools.runtime.middleware import wrap_agent_tools
from agent.tools.runtime.tool_budget import (
    clear_tool_budget,
    get_itinerary_max_tool_calls,
    reset_tool_budget,
)
from model.factory import get_chat_model
from utils.prompt_loader import load_prompt

_logger = logging.getLogger(__name__)

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)

_DEFAULT_ITINERARY: dict[str, Any] = {
    "days": [],
    "evidence": [],
    "source": "heuristic",
}

_TOOL_LABELS = {
    "maps_text_search": "POI 关键词搜索",
    "maps_around_search": "周边 POI 搜索",
    "maps_search_detail": "POI 详情",
    "maps_direction_walking": "步行路径",
    "maps_direction_driving": "驾车路径",
    "maps_distance": "距离测算",
}


def extract_json_object(text: str) -> dict[str, Any] | None:
    """Parse a JSON object from raw model output."""
    raw = (text or "").strip()
    if not raw:
        return None
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    for match in _JSON_FENCE_RE.finditer(raw):
        block = match.group(1).strip()
        try:
            parsed = json.loads(block)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue
    start = raw.find("{")
    end = raw.rfind("}")
    if start >= 0 and end > start:
        try:
            parsed = json.loads(raw[start : end + 1])
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
    return None


def normalize_itinerary(raw: Any, *, default_source: str = "heuristic") -> dict[str, Any]:
    """Ensure itinerary shape: days[], evidence[], source."""
    if not isinstance(raw, dict):
        return {**_DEFAULT_ITINERARY, "source": default_source}

    days = raw.get("days")
    evidence = raw.get("evidence")
    source = str(raw.get("source") or default_source)

    result: dict[str, Any] = {
        "days": days if isinstance(days, list) else [],
        "evidence": evidence if isinstance(evidence, list) else [],
        "source": source,
    }
    note = raw.get("note")
    if note:
        result["note"] = str(note)
    return result


def get_current_itinerary_goal(plan_steps: list[dict[str, Any]] | None) -> str:
    """Return goal text for the active itinerary plan step."""
    steps = plan_steps or []
    for step in steps:
        if step.get("assignee") != "itinerary":
            continue
        status = step.get("status") or "pending"
        if status in ("pending", "running"):
            goal = (step.get("goal") or "").strip()
            if goal:
                return goal
    for step in steps:
        if step.get("assignee") == "itinerary":
            return (step.get("goal") or "").strip()
    return ""


def parse_itinerary_from_content(content: str, *, default_source: str) -> dict[str, Any]:
    parsed = extract_json_object(content)
    if parsed:
        return normalize_itinerary(parsed, default_source=default_source)
    return normalize_itinerary(None, default_source=default_source)


def _tool_label(tool_name: str) -> str:
    if tool_name in _TOOL_LABELS:
        return _TOOL_LABELS[tool_name]
    for key, label in _TOOL_LABELS.items():
        if tool_name.endswith(key) or key in tool_name:
            return label
    return tool_name


def collect_tool_events(messages: list[BaseMessage]) -> list[dict[str, Any]]:
    """Build tool_status-like event payloads from agent message history."""
    events: list[dict[str, Any]] = []
    started: set[str] = set()
    completed: set[str] = set()
    tool_names_by_call_id: dict[str, str] = {}

    for message in messages:
        if isinstance(message, AIMessage):
            for tool_call in message.tool_calls or []:
                call_id = str(tool_call.get("id") or "")
                tool_name = str(tool_call.get("name") or "")
                if not call_id or not tool_name or call_id in started:
                    continue
                started.add(call_id)
                tool_names_by_call_id[call_id] = tool_name
                events.append({
                    "tool_name": tool_name,
                    "label": _tool_label(tool_name),
                    "action": f"调用 {_tool_label(tool_name)}",
                    "status": "running",
                })
            continue

        if isinstance(message, ToolMessage):
            call_id = str(message.tool_call_id or "")
            if not call_id or call_id in completed:
                continue
            completed.add(call_id)
            tool_name = str(
                getattr(message, "name", None)
                or tool_names_by_call_id.get(call_id)
                or "tool"
            )
            summary = str(message.content or "").strip().replace("\n", " ")
            if len(summary) > 90:
                summary = summary[:90] + "..."
            events.append({
                "tool_name": tool_name,
                "label": _tool_label(tool_name),
                "action": f"调用 {_tool_label(tool_name)}",
                "status": "done",
                "summary": summary or f"{_tool_label(tool_name)}已返回结果",
            })

    return events


def _final_ai_content(messages: list[BaseMessage]) -> str:
    for message in reversed(messages):
        if isinstance(message, AIMessage) and message.content and not message.tool_calls:
            return str(message.content).strip()
    for message in reversed(messages):
        if isinstance(message, AIMessage) and message.content:
            return str(message.content).strip()
    return ""


def _build_user_prompt(
    *,
    goal: str,
    user_query: str,
    constraints: dict[str, Any] | None,
    prefs: dict[str, Any] | None,
    facts: dict[str, Any] | None,
    compressed_context: str | dict[str, Any] | None,
    mcp_available: bool,
) -> str:
    parts = [
        "## 本步计划目标",
        goal or user_query or "（未指定）",
    ]
    if user_query and goal and user_query.strip() != goal.strip():
        parts.extend(["", "## 用户本轮消息", user_query])
    if constraints:
        parts.extend(["", "## constraints", json.dumps(constraints, ensure_ascii=False)])
    if prefs:
        parts.extend(["", "## prefs", json.dumps(prefs, ensure_ascii=False)])
    if facts:
        parts.extend(["", "## facts", json.dumps(facts, ensure_ascii=False)])
    if compressed_context:
        ctx_text = (
            json.dumps(compressed_context, ensure_ascii=False)
            if isinstance(compressed_context, dict)
            else compressed_context
        )
        parts.extend(["", "## 压缩上下文", ctx_text])
    parts.extend([
        "",
        "## 任务",
        (
            "按需调用高德 MCP 工具完成本步目标，最后只输出一个符合规范的 itinerary JSON 对象。"
            if mcp_available
            else "高德 MCP 不可用。请基于 prefs/constraints/facts 给出 heuristic 草案，"
            "设置 source 为 heuristic，并注明未含实时 POI 确认。"
        ),
    ])
    return "\n".join(parts)


def build_heuristic_itinerary(state: TripState) -> dict[str, Any]:
    """Return a minimal heuristic itinerary when MCP is unavailable."""
    goal = get_current_itinerary_goal(state.get("plan_steps"))
    user_query = state.get("user_query") or ""
    destination = ""
    prefs = state.get("prefs") or {}
    if isinstance(prefs, dict):
        for item in prefs.get("items") or []:
            if isinstance(item, dict) and item.get("key") in ("destination", "city", "目的地"):
                destination = str(item.get("value") or "")
                break

    label = destination or goal or user_query or "目的地"
    itinerary = normalize_itinerary({
        "days": [{
            "day": 1,
            "date": "",
            "stops": [{
                "name": label,
                "poi_id": "",
                "stay_minutes": 0,
                "transport_to_next": "",
                "notes": "MCP 不可用，此为常识草案，未含实时 POI 确认",
            }],
        }],
        "evidence": [],
        "source": "heuristic",
        "note": "高德 MCP 不可用或未配置 AMAP_MAPS_API_KEY，行程未含实时 POI 确认",
    })

    _logger.warning("[Itinerary] MCP unavailable; returning heuristic stub for %s", label)
    return {
        "itinerary": itinerary,
        "tool_events": [],
        "agent_trace": [{
            "assignee": "itinerary",
            "summary": "source=heuristic, mcp=no",
        }],
    }


def _create_itinerary_agent(tools: list[BaseTool]):
    return create_agent(
        model=get_chat_model("itinerary"),
        tools=wrap_agent_tools(tools, enable_map_cache=True),
        system_prompt=SystemMessage(content=load_prompt("itinerary")),
    )


def run_itinerary(state: TripState) -> dict[str, Any]:
    """Run itinerary ReAct expert; return itinerary + tool_events for SSE."""
    mcp_tools = load_amap_tools_sync()
    if not mcp_tools:
        return build_heuristic_itinerary(state)

    goal = get_current_itinerary_goal(state.get("plan_steps"))
    user_query = state.get("user_query") or ""
    user_prompt = _build_user_prompt(
        goal=goal,
        user_query=user_query,
        constraints=state.get("constraints"),
        prefs=state.get("prefs"),
        facts=state.get("facts"),
        compressed_context=state.get("compressed_context"),
        mcp_available=True,
    )
    messages = [{"role": "user", "content": user_prompt}]
    trace_id = uuid.uuid4().hex[:12]
    thread_id = state.get("thread_id") or state.get("session_id") or "itinerary"
    budget_key = f"itinerary:{thread_id}:{trace_id}"
    max_calls = get_itinerary_max_tool_calls()
    reset_tool_budget(budget_key, max_calls)
    config = {
        "configurable": {
            "thread_id": thread_id,
            "trace_id": trace_id,
            "tool_budget_key": budget_key,
        }
    }

    itinerary = normalize_itinerary(None, default_source="amap_mcp")
    tool_events: list[dict[str, Any]] = []
    invoke_error: str | None = None

    try:
        agent = _create_itinerary_agent(mcp_tools)
        result = agent.invoke({"messages": messages}, config=config)
        result_messages = result.get("messages") or []
        tool_events = collect_tool_events(result_messages)
        content = _final_ai_content(result_messages)
        itinerary = parse_itinerary_from_content(content, default_source="amap_mcp")
        if not content:
            invoke_error = "模型未返回可解析的 itinerary JSON"
            itinerary = build_heuristic_itinerary(state)["itinerary"]
            itinerary["note"] = invoke_error
            _logger.warning("[Itinerary] empty or unparseable model output")
        elif not itinerary.get("days"):
            invoke_error = "未能解析出有效行程 days"
            itinerary.setdefault("note", invoke_error)
            if not itinerary.get("source"):
                itinerary["source"] = "heuristic"
            _logger.warning("[Itinerary] parsed itinerary has no days")
    except Exception as exc:
        invoke_error = str(exc)
        _logger.exception("[Itinerary] agent invoke failed: %s", exc)
        return build_heuristic_itinerary(state)
    finally:
        clear_tool_budget(budget_key)

    trace_summary = (
        f"source={itinerary.get('source', 'unknown')}, "
        f"days={len(itinerary.get('days', []))}, "
        f"tools={len(tool_events)}, "
        f"budget={max_calls}"
    )
    if invoke_error:
        trace_summary += ", error=yes"

    return {
        "itinerary": itinerary,
        "tool_events": tool_events,
        "agent_trace": [{
            "assignee": "itinerary",
            "summary": trace_summary,
        }],
    }
