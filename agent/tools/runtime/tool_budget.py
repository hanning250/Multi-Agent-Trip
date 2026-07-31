"""Per-expert tool-call budget (hard limit within one agent invoke)."""

from __future__ import annotations

import threading
from typing import Any

from langchain_core.runnables import RunnableConfig

_lock = threading.Lock()
_counters: dict[str, int] = {}
_limits: dict[str, int] = {}

DEFAULT_ITINERARY_MAX_TOOL_CALLS = 8
TOOL_BUDGET_EXCEEDED_MSG = (
    "已达到本专家工具调用上限，请基于已有工具结果直接输出结构化 JSON，"
    "不要再发起新的工具调用。"
)


def reset_tool_budget(key: str, max_calls: int) -> None:
    """Start a fresh budget window for ``key``."""
    with _lock:
        _counters[key] = 0
        _limits[key] = max(0, int(max_calls))


def clear_tool_budget(key: str) -> None:
    with _lock:
        _counters.pop(key, None)
        _limits.pop(key, None)


def get_tool_budget_usage(key: str) -> tuple[int, int]:
    """Return (used, limit) for diagnostics."""
    with _lock:
        return int(_counters.get(key, 0)), int(_limits.get(key, 0))


def budget_key_from_config(config: RunnableConfig | None) -> str | None:
    configurable = (config or {}).get("configurable") or {}
    key = str(configurable.get("tool_budget_key") or "").strip()
    return key or None


def try_consume_tool_budget(config: RunnableConfig | None) -> str | None:
    """Increment budget; return block message when over limit, else None."""
    key = budget_key_from_config(config)
    if not key:
        return None
    with _lock:
        limit = int(_limits.get(key, 0))
        if limit <= 0:
            return None
        used = int(_counters.get(key, 0))
        if used >= limit:
            return TOOL_BUDGET_EXCEEDED_MSG
        _counters[key] = used + 1
        return None


def get_itinerary_max_tool_calls() -> int:
    """Read itinerary.max_tool_calls from memory.yml (fallback 8)."""
    try:
        from utils.config_handler import memory_conf

        section = (memory_conf or {}).get("itinerary") or {}
        raw = section.get("max_tool_calls", DEFAULT_ITINERARY_MAX_TOOL_CALLS)
        value = int(raw)
        return value if value > 0 else DEFAULT_ITINERARY_MAX_TOOL_CALLS
    except Exception:
        return DEFAULT_ITINERARY_MAX_TOOL_CALLS
