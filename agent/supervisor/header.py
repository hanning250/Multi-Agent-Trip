"""Header supervisor node: plan_steps + next routing via LLM JSON."""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from agent.supervisor.state import TripState
from model.factory import get_chat_model
from utils.prompt_loader import load_prompt

_logger = logging.getLogger(__name__)

MAX_HEADER_VISITS = 8

_VALID_NEXT = frozenset({
    "preference", "traffic_weather", "itinerary", "writer", "ask_user", "replan", "end",
})
_VALID_ASSIGNEES = frozenset({"preference", "traffic_weather", "itinerary", "writer"})
# Only expert/writer traces count as "completed work" for plan advancement.
_TRACE_COMPLETION_ASSIGNEES = frozenset({
    "preference", "traffic_weather", "itinerary", "writer",
})

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)


def completed_assignees(agent_trace: list[dict[str, Any]] | None) -> set[str]:
    """Assignees that already produced an expert/writer trace entry this turn."""
    return {
        str(entry.get("assignee"))
        for entry in (agent_trace or [])
        if isinstance(entry, dict) and entry.get("assignee") in _TRACE_COMPLETION_ASSIGNEES
    }


def extract_header_json(text: str) -> dict[str, Any] | None:
    """Parse Header LLM output into a dict (plain, fenced, or embedded JSON)."""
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


def normalize_plan_steps(raw: Any) -> list[dict[str, Any]]:
    """Ensure plan_steps is a list of step dicts with required keys."""
    if not isinstance(raw, list):
        return []
    steps: list[dict[str, Any]] = []
    for index, step in enumerate(raw):
        if not isinstance(step, dict):
            continue
        assignee = str(step.get("assignee") or "").strip()
        if assignee not in _VALID_ASSIGNEES:
            continue
        steps.append({
            "id": str(step.get("id") or str(index + 1)),
            "goal": str(step.get("goal") or "").strip(),
            "assignee": assignee,
            "status": str(step.get("status") or "pending"),
        })
    return steps


def _first_pending_assignee(
    plan_steps: list[dict[str, Any]],
    *,
    skip: set[str] | None = None,
) -> str | None:
    """Pick the next unfinished assignee; prefer pending, then running."""
    skip = skip or set()
    for status_group in (("pending",), ("running",)):
        for step in plan_steps:
            status = (step.get("status") or "pending").lower()
            if status not in status_group:
                continue
            assignee = step.get("assignee")
            if assignee in _VALID_ASSIGNEES and str(assignee) not in skip:
                return str(assignee)
    return None


def normalize_next(
    raw_next: Any,
    plan_steps: list[dict[str, Any]],
    *,
    completed: set[str] | None = None,
) -> str:
    """Normalize next assignee; never re-dispatch completed experts."""
    done = completed or set()
    next_val = str(raw_next or "").strip().lower()
    if next_val == "replan":
        return _first_pending_assignee(plan_steps, skip=done) or "writer"
    if next_val in done:
        return _first_pending_assignee(plan_steps, skip=done) or "writer"
    if next_val in _VALID_NEXT:
        return next_val
    return _first_pending_assignee(plan_steps, skip=done) or "end"


def coerce_next_away_from_completed(
    next_val: str,
    plan_steps: list[dict[str, Any]],
    completed: set[str],
) -> str:
    """If Header LLM re-picks a finished assignee, advance to the next pending step."""
    normalized = str(next_val or "").strip().lower()
    if normalized in {"ask_user", "end"}:
        return normalized
    if normalized == "replan" or normalized in completed or normalized not in _VALID_NEXT:
        return _first_pending_assignee(plan_steps, skip=completed) or "writer"
    return normalized


def apply_header_visit_limit(visits: int, *, max_visits: int = MAX_HEADER_VISITS) -> str | None:
    """Return forced ``next`` when visit count exceeds limit, else None."""
    if visits > max_visits:
        return "end"
    return None


def mark_step_status(
    plan_steps: list[dict[str, Any]],
    assignee: str,
    status: str,
) -> list[dict[str, Any]]:
    """Update status for the first matching assignee step."""
    updated: list[dict[str, Any]] = []
    marked = False
    for step in plan_steps:
        copy = dict(step)
        if not marked and copy.get("assignee") == assignee:
            copy["status"] = status
            marked = True
        updated.append(copy)
    return updated


def advance_completed_steps(
    plan_steps: list[dict[str, Any]],
    agent_trace: list[dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    """Mark plan steps done for expert assignees present in agent_trace."""
    completed = completed_assignees(agent_trace)
    if not completed:
        return plan_steps
    updated: list[dict[str, Any]] = []
    for step in plan_steps:
        copy = dict(step)
        if copy.get("assignee") in completed:
            copy["status"] = "done"
        updated.append(copy)
    return updated


def merge_plan_steps_with_completion(
    llm_steps: list[dict[str, Any]],
    prior_steps: list[dict[str, Any]],
    agent_trace: list[dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    """Prefer LLM plan structure, but keep completion status authoritative from traces."""
    base = llm_steps or prior_steps
    return advance_completed_steps(base, agent_trace)


def parse_header_response(
    raw: str,
    *,
    completed: set[str] | None = None,
) -> dict[str, Any]:
    """Parse LLM output into plan_steps, next, and optional ask_user_question."""
    parsed = extract_header_json(raw)
    if not parsed:
        return {
            "plan_steps": [],
            "next": "end",
            "ask_user_question": "",
            "parse_error": True,
        }

    plan_steps = normalize_plan_steps(parsed.get("plan_steps"))
    next_val = normalize_next(parsed.get("next"), plan_steps, completed=completed)
    ask_q = str(parsed.get("ask_user_question") or "").strip()

    if next_val == "ask_user" and not ask_q:
        ask_q = "请补充更多信息以便继续规划您的行程。"

    return {
        "plan_steps": plan_steps,
        "next": next_val,
        "ask_user_question": ask_q,
        "parse_error": False,
    }


def _build_header_user_prompt(state: TripState) -> str:
    parts = [
        "## 用户本轮消息",
        state.get("user_query") or "（空）",
        "",
        "## SharedState 摘要",
    ]

    for key in ("prefs", "facts", "itinerary", "constraints"):
        val = state.get(key)  # type: ignore[literal-required]
        if val:
            parts.append(f"- {key}: {json.dumps(val, ensure_ascii=False)[:2000]}")

    compressed = state.get("compressed_context")
    if compressed:
        if isinstance(compressed, dict):
            ctx_text = json.dumps(compressed, ensure_ascii=False)[:3000]
        else:
            ctx_text = str(compressed)[:3000]
        parts.extend(["", "## compressed_context", ctx_text])

    existing_steps = state.get("plan_steps")
    if existing_steps:
        parts.extend([
            "",
            "## 当前 plan_steps",
            json.dumps(existing_steps, ensure_ascii=False),
        ])

    trace = state.get("agent_trace")
    if trace:
        parts.extend([
            "",
            "## 已完成专家摘要 agent_trace",
            json.dumps(trace[-5:], ensure_ascii=False),
        ])

    parts.extend([
        "",
        "## 任务",
        "根据当前状态输出 JSON：plan_steps、next（及 ask_user 时的 ask_user_question）。",
        "只输出一个 JSON 对象。",
    ])
    return "\n".join(parts)


def _invoke_header_model(messages: list[dict[str, str]]) -> str:
    model = get_chat_model("header")
    resp = model.invoke(messages)
    return str(getattr(resp, "content", resp) or "").strip()


def _fallback_plan(state: TripState) -> dict[str, Any]:
    """Deterministic short plan when Header LLM fails."""
    query = state.get("user_query") or ""
    if is_traffic_short_path_query(query):
        steps = [
            {"id": "1", "goal": "查询交通天气信息", "assignee": "traffic_weather", "status": "pending"},
            {"id": "2", "goal": "生成回答", "assignee": "writer", "status": "pending"},
        ]
        return {"plan_steps": steps, "next": "traffic_weather", "ask_user_question": ""}

    steps = [
        {"id": "1", "goal": "解读偏好与约束", "assignee": "preference", "status": "pending"},
        {"id": "2", "goal": "查询交通天气", "assignee": "traffic_weather", "status": "pending"},
        {"id": "3", "goal": "策划行程", "assignee": "itinerary", "status": "pending"},
        {"id": "4", "goal": "生成回答", "assignee": "writer", "status": "pending"},
    ]
    return {"plan_steps": steps, "next": "preference", "ask_user_question": ""}


def is_traffic_short_path_query(query: str) -> bool:
    """True for weather/train/date-only asks that should skip preference/itinerary."""
    q = (query or "").strip()
    if not q:
        return False
    itinerary_kw = ("行程", "攻略", "怎么玩", "景点", "安排", "几天", "自由行", "跟团")
    if any(k in q for k in itinerary_kw):
        return False
    weather_kw = ("天气", "气温", "下雨", "下雪", "气温")
    train_kw = ("火车", "高铁", "车次", "铁路", "动车")
    date_kw = ("今天几号", "明天星期", "当前日期")
    return any(k in q for k in weather_kw + train_kw + date_kw)


def _short_path_plan(state: TripState, completed: set[str]) -> dict[str, Any] | None:
    """Deterministic Header routing for weather/train short queries."""
    if not is_traffic_short_path_query(state.get("user_query") or ""):
        return None
    base = _fallback_plan(state)
    steps = advance_completed_steps(base["plan_steps"], [
        {"assignee": name} for name in completed
    ])
    if "traffic_weather" not in completed:
        steps = mark_step_status(steps, "traffic_weather", "running")
        return {
            "plan_steps": steps,
            "next": "traffic_weather",
            "ask_user_question": "",
        }
    if "writer" not in completed:
        steps = mark_step_status(steps, "writer", "running")
        return {
            "plan_steps": steps,
            "next": "writer",
            "ask_user_question": "",
        }
    return {
        "plan_steps": steps,
        "next": "end",
        "ask_user_question": "",
    }


def header_plan(state: TripState) -> dict[str, Any]:
    """Call Header LLM and return partial state: plan_steps, next, ask_user_question."""
    visits = int(state.get("header_visits") or 0) + 1
    forced = apply_header_visit_limit(visits)
    if forced:
        _logger.warning("[Header] max visits (%s) exceeded, forcing next=%s", MAX_HEADER_VISITS, forced)
        plan_steps = advance_completed_steps(state.get("plan_steps") or [], state.get("agent_trace"))
        return {
            "header_visits": visits,
            "plan_steps": plan_steps,
            "next": forced,
            "ask_user_question": "",
            "agent_trace": [{
                "assignee": "header",
                "summary": f"loop_limit reached at visit {visits}",
            }],
        }

    trace = state.get("agent_trace")
    completed = completed_assignees(trace)
    short = _short_path_plan(state, completed)
    if short is not None:
        next_val = str(short["next"])
        return {
            "header_visits": visits,
            "plan_steps": short["plan_steps"],
            "next": next_val,
            "ask_user_question": "",
            "agent_trace": [{
                "assignee": "header",
                "summary": f"next={next_val}, short_path=yes, steps={len(short['plan_steps'])}",
            }],
        }

    plan_steps = advance_completed_steps(state.get("plan_steps") or [], trace)
    system_prompt = load_prompt("header")
    user_prompt = _build_header_user_prompt({**state, "plan_steps": plan_steps})
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    parsed: dict[str, Any]
    try:
        raw = _invoke_header_model(messages)
        parsed = parse_header_response(raw, completed=completed)
        if parsed.get("parse_error"):
            _logger.warning("[Header] JSON parse failed, using fallback plan")
            fallback = _fallback_plan(state)
            parsed = {
                "plan_steps": fallback["plan_steps"],
                "next": fallback["next"],
                "ask_user_question": "",
                "parse_error": False,
            }
    except Exception as exc:
        _logger.exception("[Header] LLM invoke failed: %s", exc)
        fallback = _fallback_plan(state)
        parsed = {
            "plan_steps": fallback["plan_steps"],
            "next": fallback["next"],
            "ask_user_question": "",
            "parse_error": False,
        }

    final_steps = merge_plan_steps_with_completion(
        parsed.get("plan_steps") or [],
        plan_steps,
        trace,
    )
    next_val = coerce_next_away_from_completed(
        str(parsed.get("next") or ""),
        final_steps,
        completed,
    )
    if next_val in _VALID_ASSIGNEES:
        final_steps = mark_step_status(final_steps, next_val, "running")

    trace_summary = f"next={next_val}, steps={len(final_steps)}"
    return {
        "header_visits": visits,
        "plan_steps": final_steps,
        "next": next_val,
        "ask_user_question": parsed.get("ask_user_question") or "",
        "agent_trace": [{
            "assignee": "header",
            "summary": trace_summary,
        }],
    }


def header_node(state: TripState) -> dict[str, Any]:
    """LangGraph node wrapper for header_plan."""
    return header_plan(state)
