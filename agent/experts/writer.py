"""Writer expert: synthesize final Chinese answer + ExplainState from SharedState."""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from agent.supervisor.state import TripState
from model.factory import get_chat_model
from utils.prompt_loader import load_prompt

_logger = logging.getLogger(__name__)

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)

_MEMORY_TYPE_LABELS = {
    "profile": "用户画像",
    "preference": "偏好",
    "dislike": "避雷偏好",
    "constraint": "约束条件",
    "episodic": "旅行经历",
    "trip_history": "旅行经历",
}

_ASSIGNEE_TITLES = {
    "header": "任务规划",
    "preference": "偏好解读",
    "traffic_weather": "交通天气",
    "itinerary": "行程策划",
    "writer": "生成建议",
}

_CAPABILITY_DEFS: dict[str, tuple[str, str]] = {
    "weather": ("天气查询", "使用了目的地天气信息"),
    "train": ("车次查询", "使用了火车/高铁车次信息"),
    "itinerary": ("行程规划", "使用了按日行程安排"),
    "memory": ("记忆系统", "结合了历史偏好"),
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


def pref_item_to_memory(item: dict[str, Any]) -> dict[str, Any] | None:
    """Map a prefs item to UsedMemoryItem when it carries a memory id."""
    if not isinstance(item, dict):
        return None
    mem_id = item.get("id") or item.get("memory_id")
    if not mem_id:
        return None

    mem_type = str(item.get("type") or "preference")
    content = str(item.get("content") or "").strip()
    if not content:
        key = str(item.get("key") or "").strip()
        value = str(item.get("value") or "").strip()
        if key and value:
            content = f"{key}: {value}"
        elif value:
            content = value
        elif key:
            content = key

    confidence_raw = item.get("confidence")
    try:
        confidence = float(confidence_raw if confidence_raw is not None else 0.8)
    except (TypeError, ValueError):
        confidence = 0.8

    result: dict[str, Any] = {
        "id": str(mem_id),
        "type": mem_type,
        "type_label": _MEMORY_TYPE_LABELS.get(mem_type, mem_type),
        "content": content or str(mem_id),
        "confidence": confidence,
    }
    correction = item.get("correction")
    if correction in ("ignored_once", "paused"):
        result["correction"] = correction
    return result


def build_memories_used(prefs: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Build memories_used from prefs items that reference L3 memory ids."""
    if not isinstance(prefs, dict):
        return []
    items: list[dict[str, Any]] = []
    for raw in prefs.get("items") or []:
        mapped = pref_item_to_memory(raw) if isinstance(raw, dict) else None
        if mapped:
            items.append(mapped)
    return items


def _normalize_step_status(status: str | None) -> str:
    raw = (status or "pending").lower()
    if raw in ("running", "done", "pending"):
        return raw
    if raw in ("completed", "finished", "success"):
        return "done"
    if raw in ("failed", "error"):
        return "done"
    return "pending"


def build_timeline(
    plan_steps: list[dict[str, Any]] | None,
    agent_trace: list[dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    """Build timeline steps from plan_steps enriched with agent_trace summaries."""
    trace_by_assignee: dict[str, list[str]] = {}
    for entry in agent_trace or []:
        if not isinstance(entry, dict):
            continue
        assignee = str(entry.get("assignee") or "")
        summary = str(entry.get("summary") or "").strip()
        if assignee and summary:
            trace_by_assignee.setdefault(assignee, []).append(summary)

    timeline: list[dict[str, Any]] = []
    steps = plan_steps or []
    for index, step in enumerate(steps):
        if not isinstance(step, dict):
            continue
        assignee = str(step.get("assignee") or "step")
        step_id = str(step.get("id") or f"step-{index}")
        status = _normalize_step_status(step.get("status"))
        goal = str(step.get("goal") or "").strip()
        trace_bits = trace_by_assignee.get(assignee, [])
        detail_parts = [p for p in [goal, *trace_bits] if p]
        detail = " · ".join(detail_parts) if detail_parts else _ASSIGNEE_TITLES.get(assignee, assignee)
        timeline.append({
            "id": step_id,
            "title": _ASSIGNEE_TITLES.get(assignee, assignee),
            "detail": detail,
            "status": status,
        })

    if not any(str(s.get("assignee")) == "writer" for s in steps if isinstance(s, dict)):
        writer_summaries = trace_by_assignee.get("writer", [])
        timeline.append({
            "id": "writer",
            "title": _ASSIGNEE_TITLES["writer"],
            "detail": writer_summaries[0] if writer_summaries else "汇总专家结果并成稿",
            "status": "done",
        })
    else:
        for item in timeline:
            if item.get("title") == _ASSIGNEE_TITLES["writer"]:
                item["status"] = "done"
                break

    return timeline


def _weather_evidence(facts: dict[str, Any]) -> list[dict[str, str]]:
    evidence: list[dict[str, str]] = []
    for index, row in enumerate(facts.get("weather") or []):
        if not isinstance(row, dict):
            continue
        city = str(row.get("city") or row.get("location") or "").strip()
        summary = str(row.get("summary") or row.get("text") or "").strip()
        dates = str(row.get("dates") or row.get("date") or "").strip()
        parts = [p for p in (city, dates, summary) if p]
        if not parts:
            continue
        evidence.append({
            "id": f"weather-{index}",
            "label": "天气",
            "content": "，".join(parts),
        })
    return evidence


def _train_evidence(facts: dict[str, Any]) -> list[dict[str, str]]:
    evidence: list[dict[str, str]] = []
    for index, row in enumerate(facts.get("trains") or []):
        if not isinstance(row, dict):
            continue
        origin = str(row.get("from") or row.get("origin") or "").strip()
        dest = str(row.get("to") or row.get("destination") or "").strip()
        date = str(row.get("date") or "").strip()
        items = row.get("items") or []
        count = len(items) if isinstance(items, list) else 0
        route = f"{origin}→{dest}" if origin and dest else origin or dest
        detail_parts = [p for p in (route, date) if p]
        if count:
            detail_parts.append(f"{count} 个车次")
        if not detail_parts:
            continue
        evidence.append({
            "id": f"train-{index}",
            "label": "车次",
            "content": "，".join(detail_parts),
        })
    return evidence


def _itinerary_evidence(itinerary: dict[str, Any]) -> list[dict[str, str]]:
    evidence: list[dict[str, str]] = []
    for index, row in enumerate(itinerary.get("evidence") or []):
        if isinstance(row, dict):
            label = str(row.get("label") or row.get("source_tool") or "POI").strip()
            content = str(
                row.get("content")
                or row.get("note")
                or row.get("name")
                or row.get("poi_id")
                or ""
            ).strip()
            if not content and row.get("poi_id"):
                content = f"POI {row.get('poi_id')}"
        else:
            label = "行程依据"
            content = str(row).strip()
        if not content:
            continue
        evidence.append({
            "id": f"itinerary-evidence-{index}",
            "label": label or "行程依据",
            "content": content,
        })

    days = itinerary.get("days") or []
    if isinstance(days, list) and days and not evidence:
        stop_names: list[str] = []
        for day in days:
            if not isinstance(day, dict):
                continue
            for stop in day.get("stops") or []:
                if isinstance(stop, dict):
                    name = str(stop.get("name") or "").strip()
                    if name:
                        stop_names.append(name)
        if stop_names:
            preview = "、".join(stop_names[:6])
            if len(stop_names) > 6:
                preview += " 等"
            evidence.append({
                "id": "itinerary-days",
                "label": "行程安排",
                "content": preview,
            })
    return evidence


def build_evidence(
    facts: dict[str, Any] | None,
    itinerary: dict[str, Any] | None,
    memories_used: list[dict[str, Any]],
) -> list[dict[str, str]]:
    """Build evidence list from facts, itinerary, and referenced memories."""
    evidence: list[dict[str, str]] = []
    facts_dict = facts if isinstance(facts, dict) else {}
    itinerary_dict = itinerary if isinstance(itinerary, dict) else {}

    evidence.extend(_weather_evidence(facts_dict))
    evidence.extend(_train_evidence(facts_dict))
    evidence.extend(_itinerary_evidence(itinerary_dict))

    as_of = str(facts_dict.get("as_of_date") or "").strip()
    if as_of:
        evidence.append({
            "id": "facts-as-of",
            "label": "数据日期",
            "content": as_of,
        })

    for row in facts_dict.get("errors") or []:
        if not isinstance(row, dict):
            continue
        message = str(row.get("message") or "").strip()
        if message:
            evidence.append({
                "id": f"facts-error-{len(evidence)}",
                "label": "查询限制",
                "content": message,
            })

    source = str(itinerary_dict.get("source") or "").strip()
    if source == "heuristic":
        note = str(itinerary_dict.get("note") or "行程未含实时 POI 确认").strip()
        evidence.append({
            "id": "itinerary-source",
            "label": "行程来源",
            "content": note,
        })

    for memory in memories_used:
        evidence.append({
            "id": f"memory-{memory['id']}",
            "label": memory.get("type_label", "偏好"),
            "content": str(memory.get("content") or ""),
        })

    return evidence


def build_capabilities(
    facts: dict[str, Any] | None,
    itinerary: dict[str, Any] | None,
    memories_used: list[dict[str, Any]],
) -> list[dict[str, str]]:
    """Infer capability cards from facts, itinerary, and memory usage."""
    caps: list[dict[str, str]] = []
    facts_dict = facts if isinstance(facts, dict) else {}
    itinerary_dict = itinerary if isinstance(itinerary, dict) else {}

    if facts_dict.get("weather"):
        label, detail = _CAPABILITY_DEFS["weather"]
        caps.append({"id": "weather", "label": label, "detail": detail})
    if facts_dict.get("trains"):
        label, detail = _CAPABILITY_DEFS["train"]
        caps.append({"id": "train", "label": label, "detail": detail})

    has_itinerary = bool(itinerary_dict.get("days")) or bool(itinerary_dict.get("evidence"))
    if has_itinerary or itinerary_dict.get("source"):
        label, detail = _CAPABILITY_DEFS["itinerary"]
        if itinerary_dict.get("source") == "heuristic":
            detail = "基于常识草案，未含实时 POI 确认"
        caps.append({"id": "itinerary", "label": label, "detail": detail})

    if memories_used:
        label, detail = _CAPABILITY_DEFS["memory"]
        caps.append({"id": "memory", "label": label, "detail": detail})

    return caps


def build_explain(state: TripState) -> dict[str, Any]:
    """Build ExplainState-shaped dict from SharedState without LLM."""
    memories_used = build_memories_used(state.get("prefs"))
    return {
        "capabilities": build_capabilities(
            state.get("facts"),
            state.get("itinerary"),
            memories_used,
        ),
        "evidence": build_evidence(
            state.get("facts"),
            state.get("itinerary"),
            memories_used,
        ),
        "timeline": build_timeline(state.get("plan_steps"), state.get("agent_trace")),
        "memories_used": memories_used,
    }


def _build_user_prompt(
    *,
    user_query: str,
    constraints: dict[str, Any] | None,
    prefs: dict[str, Any] | None,
    facts: dict[str, Any] | None,
    itinerary: dict[str, Any] | None,
    assumptions: Any | None,
    conflicts_resolved: Any | None,
) -> str:
    parts = [
        "## 用户本轮消息",
        user_query or "（空）",
    ]
    if constraints:
        parts.extend(["", "## constraints", json.dumps(constraints, ensure_ascii=False)])
    if prefs:
        parts.extend(["", "## prefs", json.dumps(prefs, ensure_ascii=False)])
    if facts:
        parts.extend(["", "## facts", json.dumps(facts, ensure_ascii=False)])
    if itinerary:
        parts.extend(["", "## itinerary", json.dumps(itinerary, ensure_ascii=False)])
    if assumptions:
        parts.extend(["", "## assumptions", json.dumps(assumptions, ensure_ascii=False)])
    if conflicts_resolved:
        parts.extend([
            "",
            "## conflicts_resolved",
            json.dumps(conflicts_resolved, ensure_ascii=False),
        ])
    parts.extend([
        "",
        "## 任务",
        "请基于以上结构化结果，输出面向用户的完整中文正文 final_answer。",
        "不要输出 explain（已由系统根据 state 生成）。",
        "可直接输出中文正文；若用 JSON，则仅包含 {\"final_answer\": \"...\"}。",
        "车次、天气等数字与事实必须以 facts 为准；若 facts.errors 非空或 itinerary.source 为 heuristic，须说明限制。",
    ])
    return "\n".join(parts)


def _parse_final_answer(raw: str) -> str:
    text = (raw or "").strip()
    if not text:
        return ""
    parsed = extract_json_object(text)
    if parsed and parsed.get("final_answer"):
        return str(parsed["final_answer"]).strip()
    return text


def _looks_mojibake(text: str) -> bool:
    """Detect placeholder/mojibake query strings like '?????????'."""
    raw = (text or "").strip()
    if not raw:
        return False
    if any("\u4e00" <= ch <= "\u9fff" for ch in raw):
        return False
    if "\ufffd" in raw:
        return True
    q_count = sum(1 for ch in raw if ch in "?¿")
    return q_count >= 3 and q_count / max(len(raw), 1) >= 0.5


def _fallback_final_answer(state: TripState) -> str:
    """Deterministic answer when the writer model fails; prefer real facts."""
    user_query = (state.get("user_query") or "").strip()
    if _looks_mojibake(user_query):
        user_query = ""

    facts = state.get("facts") or {}
    weather_lines: list[str] = []
    error_lines: list[str] = []
    if isinstance(facts, dict):
        for row in facts.get("weather") or []:
            if not isinstance(row, dict):
                continue
            summary = str(row.get("summary") or "").strip()
            city = str(row.get("city") or "").strip()
            dates = str(row.get("dates") or row.get("date") or "").strip()
            if summary:
                prefix = "、".join(p for p in (city, dates) if p)
                weather_lines.append(f"{prefix}：{summary}" if prefix else summary)
            elif city:
                weather_lines.append(f"已查询 {city} 天气。")
        for row in facts.get("errors") or []:
            if isinstance(row, dict):
                message = str(row.get("message") or "").strip()
                if message:
                    error_lines.append(message)

    if weather_lines:
        parts = []
        if user_query:
            parts.append(f"关于「{user_query}」，查询结果如下：")
        else:
            parts.append("天气查询结果如下：")
        parts.extend(f"- {line}" for line in weather_lines)
        if isinstance(facts, dict) and facts.get("as_of_date"):
            parts.append(f"- 基准日期：{facts['as_of_date']}")
        if error_lines:
            parts.append("- 其他限制：" + "；".join(error_lines[:2]))
        return "\n".join(parts)

    topic = user_query or "您的出行问题"
    parts = [f"关于「{topic}」，根据当前已收集信息："]

    if isinstance(facts, dict) and facts.get("trains"):
        parts.append("- 已参考车次查询结果。")
    for message in error_lines[:3]:
        parts.append(f"- 限制：{message}")

    itinerary = state.get("itinerary") or {}
    if isinstance(itinerary, dict) and itinerary.get("days"):
        parts.append("- 已整理按日行程建议。")
    elif isinstance(itinerary, dict) and itinerary.get("source") == "heuristic":
        parts.append("- 行程为常识草案，未含实时 POI 确认。")

    if len(parts) == 1:
        parts.append("- 暂无足够结构化结果。")

    parts.append("详细建议生成暂时失败，请稍后重试或补充更多信息。")
    return "\n".join(parts)


def _invoke_writer_model(messages: list[dict[str, str]]) -> str:
    model = get_chat_model("writer")
    resp = model.invoke(messages)
    return str(getattr(resp, "content", resp) or "").strip()


def run_writer(state: TripState) -> dict[str, Any]:
    """Synthesize final_answer (LLM) and explain (deterministic) from SharedState."""
    explain = build_explain(state)
    user_query = state.get("user_query") or ""

    system_prompt = load_prompt("writer")
    user_prompt = _build_user_prompt(
        user_query=user_query,
        constraints=state.get("constraints"),
        prefs=state.get("prefs"),
        facts=state.get("facts"),
        itinerary=state.get("itinerary"),
        assumptions=state.get("assumptions"),
        conflicts_resolved=state.get("conflicts_resolved"),
    )
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    final_answer = ""
    invoke_error: str | None = None
    try:
        raw = _invoke_writer_model(messages)
        final_answer = _parse_final_answer(raw)
        if not final_answer:
            invoke_error = "模型未返回有效 final_answer"
            _logger.warning("[Writer] empty or unparseable model output")
    except Exception as exc:
        invoke_error = str(exc)
        _logger.exception("[Writer] LLM invoke failed: %s", exc)

    if not final_answer:
        final_answer = _fallback_final_answer(state)

    trace_summary = (
        f"answer_chars={len(final_answer)}, "
        f"capabilities={len(explain.get('capabilities', []))}, "
        f"evidence={len(explain.get('evidence', []))}"
    )
    if invoke_error:
        trace_summary += ", error=yes"

    return {
        "final_answer": final_answer,
        "explain": explain,
        "agent_trace": [{
            "assignee": "writer",
            "summary": trace_summary,
        }],
    }
