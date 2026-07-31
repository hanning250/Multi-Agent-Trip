"""Redis cache for Amap / map MCP tool results (POI is cacheable; weather is not)."""

from __future__ import annotations

import hashlib
import json
import logging
import re
from typing import Any

from memory.redis_client import get_redis_sync
from utils.config_handler import memory_conf

_logger = logging.getLogger(__name__)

_DEFAULT_TTL = 1800  # 30 minutes
_KEY_PREFIX = "map:cache"
_CACHEABLE_NAME_RE = re.compile(
    r"(maps_text_search|maps_around_search|maps_search_detail|"
    r"maps_direction_walking|maps_direction_driving|maps_distance)",
    re.IGNORECASE,
)


def map_cache_enabled() -> bool:
    section = (memory_conf or {}).get("map_cache") or {}
    if "enabled" in section:
        return bool(section.get("enabled"))
    return True


def map_cache_ttl_seconds() -> int:
    section = (memory_conf or {}).get("map_cache") or {}
    try:
        value = int(section.get("ttl_seconds", _DEFAULT_TTL))
        return value if value > 0 else _DEFAULT_TTL
    except (TypeError, ValueError):
        return _DEFAULT_TTL


def is_map_cacheable_tool(tool_name: str) -> bool:
    return bool(_CACHEABLE_NAME_RE.search(tool_name or ""))


def _normalize_value(value: Any) -> Any:
    if isinstance(value, str):
        return " ".join(value.strip().lower().split())
    if isinstance(value, dict):
        return {str(k): _normalize_value(v) for k, v in sorted(value.items(), key=lambda x: str(x[0]))}
    if isinstance(value, (list, tuple)):
        return [_normalize_value(v) for v in value]
    return value


def build_map_cache_key(tool_name: str, kwargs: dict[str, Any]) -> str:
    payload = {
        "tool": (tool_name or "").strip().lower(),
        "args": _normalize_value(kwargs or {}),
    }
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:40]
    return f"{_KEY_PREFIX}:{digest}"


def _looks_like_error_result(text: str) -> bool:
    lowered = (text or "").strip().lower()
    if not lowered:
        return True
    markers = ("失败", "错误", "error", "invalid", "超时", "timeout", "未配置", "拒绝")
    return any(m in lowered for m in markers)


def get_cached_map_result(tool_name: str, kwargs: dict[str, Any]) -> str | None:
    if not map_cache_enabled() or not is_map_cacheable_tool(tool_name):
        return None
    client = get_redis_sync()
    if client is None:
        return None
    key = build_map_cache_key(tool_name, kwargs)
    try:
        raw = client.get(key)
        if not raw:
            return None
        text = raw.decode("utf-8") if isinstance(raw, (bytes, bytearray)) else str(raw)
        if _looks_like_error_result(text):
            return None
        _logger.info("[MapCache] hit tool=%s key=%s", tool_name, key)
        return text
    except Exception as exc:
        _logger.warning("[MapCache] get failed: %s", exc)
        return None


def set_cached_map_result(tool_name: str, kwargs: dict[str, Any], result: Any) -> None:
    if not map_cache_enabled() or not is_map_cacheable_tool(tool_name):
        return
    text = str(result or "").strip()
    if _looks_like_error_result(text):
        return
    client = get_redis_sync()
    if client is None:
        return
    key = build_map_cache_key(tool_name, kwargs)
    try:
        client.setex(key, map_cache_ttl_seconds(), text.encode("utf-8"))
        _logger.info("[MapCache] set tool=%s key=%s ttl=%s", tool_name, key, map_cache_ttl_seconds())
    except Exception as exc:
        _logger.warning("[MapCache] set failed: %s", exc)
