"""Preference expert: L3 interpretation + optional in-graph context compression."""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from sqlalchemy.orm import Session as DBSession

from agent.supervisor.state import TripState
from memory.orchestrator import MemoryOrchestrator, get_memory_orchestrator
from model.factory import get_chat_model
from utils.config_handler import memory_conf
from utils.prompt_loader import load_prompt

_logger = logging.getLogger(__name__)

_DEFAULT_COMPRESS_THRESHOLD = 12000
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)


def get_compress_char_threshold() -> int:
    """Read context_compress_char_threshold from memory.yml (top-level or hierarchy)."""
    mc = memory_conf or {}
    val = mc.get("context_compress_char_threshold")
    if val is None:
        hierarchy = mc.get("hierarchy") or {}
        val = hierarchy.get("context_compress_char_threshold")
    return int(val if val is not None else _DEFAULT_COMPRESS_THRESHOLD)


def should_compress_context(context: str, *, threshold: int | None = None) -> bool:
    """Return True when memory_context exceeds configured char threshold."""
    limit = threshold if threshold is not None else get_compress_char_threshold()
    return len(context or "") > limit


def _extract_json_object(text: str) -> dict[str, Any] | None:
    raw = (text or "").strip()
    if not raw:
        return None
    for candidate in (raw,):
        try:
            parsed = json.loads(candidate)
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


def _normalize_prefs(raw: Any) -> dict[str, Any]:
    """Ensure prefs shape: {items: [...], notes: str}."""
    if not isinstance(raw, dict):
        return {"items": [], "notes": ""}

    if "items" in raw:
        items = raw.get("items")
        if not isinstance(items, list):
            items = []
        return {"items": items, "notes": str(raw.get("notes") or "")}

    items: list[Any] = []
    notes = ""
    for key, value in raw.items():
        if key == "notes":
            notes = str(value or "")
            continue
        if value is None or value == "" or value == []:
            continue
        items.append({"key": key, "value": value})
    return {"items": items, "notes": notes}


def _resolve_memory_context(
    state: TripState,
    *,
    db: DBSession,
    orchestrator: MemoryOrchestrator,
    memory_service: Any | None,
) -> str:
    existing = (state.get("memory_context") or "").strip()
    if existing:
        return existing

    session_id = state.get("session_id") or ""
    user_id = state.get("user_id") or ""
    query = state.get("user_query") or ""

    if memory_service is not None and orchestrator._memory_service is None:
        orchestrator._memory_service = memory_service

    wm = orchestrator.build_working_memory(
        db,
        session_id=session_id,
        user_id=user_id,
        current_query=query or None,
        include_l3=True,
    )
    return wm.prompt_fragment or ""


def _build_user_prompt(
    *,
    user_query: str,
    memory_context: str,
    constraints: dict[str, Any] | None,
    existing_prefs: dict[str, Any] | None,
    need_compress: bool,
) -> str:
    parts = [
        "## 用户本轮消息",
        user_query or "（空）",
        "",
        "## 工作记忆 / 上下文",
        memory_context or "（无）",
    ]
    if constraints:
        parts.extend(["", "## 已有 constraints", json.dumps(constraints, ensure_ascii=False)])
    if existing_prefs:
        parts.extend(["", "## 已有 prefs", json.dumps(existing_prefs, ensure_ascii=False)])
    if need_compress:
        parts.extend([
            "",
            "## 任务",
            "上下文已超过压缩阈值。请输出 JSON，包含：",
            "1. prefs: { items: [...], notes: str } — 与本题相关的偏好条目",
            "2. compressed_context: { constraints_echo, prefs, l2_digest, recent_turns_digest, dropped_note }",
        ])
    else:
        parts.extend([
            "",
            "## 任务",
            "上下文未超阈值。请输出 JSON：",
            "1. prefs: { items: [...], notes: str }",
            "2. compressed_context: null",
        ])
    parts.append("")
    parts.append("只输出一个 JSON 对象，不要其它说明。")
    return "\n".join(parts)


def _invoke_preference_model(messages: list[dict[str, str]]) -> str:
    model = get_chat_model("preference")
    try:
        resp = model.invoke(messages)
    except TypeError:
        resp = model.invoke(messages)
    return str(getattr(resp, "content", resp) or "").strip()


def _maybe_trigger_l2_summary(
    *,
    db: DBSession,
    session_id: str,
    user_id: str,
    orchestrator: MemoryOrchestrator,
) -> bool:
    uncovered = orchestrator.estimate_uncovered_turns(db, session_id)
    if not orchestrator.summary_gen.should_generate(uncovered):
        return False
    _logger.info(
        "[Preference] compress path + uncovered_turns=%s, triggering L2 summary",
        uncovered,
    )
    result = orchestrator.generate_and_save_summary_sync(
        db, session_id=session_id, user_id=user_id,
    )
    return result is not None


def run_preference(
    state: TripState,
    *,
    db: DBSession,
    memory_service: Any | None = None,
    orchestrator: MemoryOrchestrator | None = None,
) -> dict[str, Any]:
    """Interpret L3 prefs and optionally compress memory_context for downstream experts."""
    orch = orchestrator or get_memory_orchestrator()
    user_query = state.get("user_query") or ""
    session_id = state.get("session_id") or ""
    user_id = state.get("user_id") or ""

    memory_context = _resolve_memory_context(
        state, db=db, orchestrator=orch, memory_service=memory_service,
    )
    need_compress = should_compress_context(memory_context)

    system_prompt = load_prompt("preference")
    user_prompt = _build_user_prompt(
        user_query=user_query,
        memory_context=memory_context,
        constraints=state.get("constraints"),
        existing_prefs=state.get("prefs"),
        need_compress=need_compress,
    )
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    prefs: dict[str, Any] = {"items": [], "notes": ""}
    compressed_context: str | dict[str, Any] = memory_context

    try:
        raw = _invoke_preference_model(messages)
        parsed = _extract_json_object(raw)
        if parsed:
            prefs = _normalize_prefs(parsed.get("prefs"))
            if need_compress:
                cc = parsed.get("compressed_context")
                if isinstance(cc, dict):
                    compressed_context = cc
                elif cc is not None:
                    compressed_context = {"digest": str(cc)}
            else:
                compressed_context = memory_context
        else:
            _logger.warning("[Preference] failed to parse JSON from model output")
    except Exception as exc:
        _logger.exception("[Preference] LLM invoke failed: %s", exc)

    l2_triggered = False
    if need_compress and session_id and user_id:
        try:
            l2_triggered = _maybe_trigger_l2_summary(
                db=db,
                session_id=session_id,
                user_id=user_id,
                orchestrator=orch,
            )
        except Exception as exc:
            _logger.exception("[Preference] L2 summary trigger failed: %s", exc)

    trace_summary = (
        f"prefs={len(prefs.get('items', []))} items, "
        f"compress={'yes' if need_compress else 'no'}"
    )
    if l2_triggered:
        trace_summary += ", l2_summary=triggered"

    return {
        "prefs": prefs,
        "compressed_context": compressed_context,
        "agent_trace": [{
            "assignee": "preference",
            "summary": trace_summary,
        }],
    }
