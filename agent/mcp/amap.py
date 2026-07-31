"""Amap MCP tool loader with P0 allowlist filtering."""

from __future__ import annotations

import asyncio
import logging
import os
from typing import Any

_logger = logging.getLogger(__name__)

# Exact tool names from @amap/amap-maps-mcp-server list_tools (P0 itinerary subset).
# Verified against official server: maps_text_search, maps_around_search,
# maps_search_detail, maps_direction_walking, maps_direction_driving, maps_distance.
# Excluded: maps_weather (handled by traffic_weather expert).
AMAP_P0_ALLOWLIST: set[str] = {
    "maps_text_search",
    "maps_around_search",
    "maps_search_detail",
    "maps_direction_walking",
    "maps_direction_driving",
    "maps_distance",
}

_WEATHER_NAME_MARKERS = ("weather", "forecast")


def _tool_name(tool: Any) -> str:
    return str(getattr(tool, "name", "") or "")


def _is_weather_tool(name: str) -> bool:
    lower = name.lower()
    return any(marker in lower for marker in _WEATHER_NAME_MARKERS)


def _matches_p0_alias(name: str) -> bool:
    """Accept close aliases when MCP prefixes or suffixes differ slightly."""
    lower = name.lower()
    for allowed in AMAP_P0_ALLOWLIST:
        if lower == allowed or lower.endswith(allowed) or allowed in lower:
            return True
    return False


def filter_amap_tools(tools: list[Any]) -> list[Any]:
    """Keep only P0 allowlisted Amap tools; always drop weather tools."""
    kept: list[Any] = []
    for tool in tools:
        name = _tool_name(tool)
        if not name:
            continue
        if _is_weather_tool(name):
            _logger.debug("[AmapMCP] dropping weather tool: %s", name)
            continue
        if name in AMAP_P0_ALLOWLIST or _matches_p0_alias(name):
            kept.append(tool)
        else:
            _logger.debug("[AmapMCP] dropping non-P0 tool: %s", name)
    return kept


def _amap_api_key() -> str | None:
    key = (os.environ.get("AMAP_MAPS_API_KEY") or "").strip()
    return key or None


def _build_mcp_client_config(api_key: str) -> dict[str, dict[str, Any]]:
    return {
        "amap": {
            "transport": "stdio",
            "command": "npx",
            "args": ["-y", "@amap/amap-maps-mcp-server"],
            "env": {**os.environ, "AMAP_MAPS_API_KEY": api_key},
        }
    }


async def load_amap_tools() -> list[Any]:
    """Connect to Amap MCP server and return P0-filtered LangChain tools."""
    api_key = _amap_api_key()
    if not api_key:
        _logger.warning("[AmapMCP] AMAP_MAPS_API_KEY not set; skipping MCP load")
        return []

    try:
        from langchain_mcp_adapters.client import MultiServerMCPClient
    except ImportError as exc:
        _logger.warning("[AmapMCP] langchain-mcp-adapters not installed: %s", exc)
        return []

    try:
        client = MultiServerMCPClient(_build_mcp_client_config(api_key))
        raw_tools = await client.get_tools()
        filtered = filter_amap_tools(list(raw_tools))
        _logger.info(
            "[AmapMCP] loaded %s tools (%s after P0 filter)",
            len(raw_tools),
            len(filtered),
        )
        return filtered
    except Exception as exc:
        _logger.exception("[AmapMCP] failed to load tools: %s", exc)
        return []


def load_amap_tools_sync() -> list[Any]:
    """Sync wrapper for load_amap_tools (for sync expert nodes)."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(load_amap_tools())

    import concurrent.futures

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, load_amap_tools()).result()
