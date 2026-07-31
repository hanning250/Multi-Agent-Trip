"""Traffic MCP loader: 和风天气 + 火车 两个本地 MCP Server。"""

from __future__ import annotations

import asyncio
import logging
import os
import sys
from pathlib import Path
from typing import Any

from utils.path_tool import get_project_root

_logger = logging.getLogger(__name__)

TRAFFIC_MCP_ALLOWLIST: set[str] = {
    "get_weather",
    "get_train_traffic",
}


def _tool_name(tool: Any) -> str:
    return str(getattr(tool, "name", "") or "")


def filter_traffic_mcp_tools(tools: list[Any]) -> list[Any]:
    """Keep weather/train tools only (drop unexpected extras)."""
    kept: list[Any] = []
    for tool in tools:
        name = _tool_name(tool)
        if name in TRAFFIC_MCP_ALLOWLIST or any(
            name.endswith(allowed) or allowed in name.lower()
            for allowed in TRAFFIC_MCP_ALLOWLIST
        ):
            kept.append(tool)
        else:
            _logger.debug("[TrafficMCP] dropping unexpected tool: %s", name)
    return kept


def build_traffic_mcp_client_config() -> dict[str, dict[str, Any]]:
    """stdio 连接配置：weather_server + train_server。"""
    root = Path(get_project_root())
    weather_script = str(root / "mcp_servers" / "weather_server.py")
    train_script = str(root / "mcp_servers" / "train_server.py")
    python_exe = sys.executable
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(
            [str(root), os.environ.get("PYTHONPATH", "")]
        ).rstrip(os.pathsep),
    }
    return {
        "weather": {
            "transport": "stdio",
            "command": python_exe,
            "args": [weather_script],
            "env": env,
        },
        "train": {
            "transport": "stdio",
            "command": python_exe,
            "args": [train_script],
            "env": env,
        },
    }


async def load_traffic_mcp_tools() -> list[Any]:
    """Connect to weather + train MCP servers and return LangChain tools."""
    try:
        from langchain_mcp_adapters.client import MultiServerMCPClient
    except ImportError as exc:
        _logger.warning("[TrafficMCP] langchain-mcp-adapters not installed: %s", exc)
        return []

    try:
        client = MultiServerMCPClient(build_traffic_mcp_client_config())
        raw_tools = await client.get_tools()
        filtered = filter_traffic_mcp_tools(list(raw_tools))
        _logger.info(
            "[TrafficMCP] loaded %s tools (%s after filter)",
            len(raw_tools),
            len(filtered),
        )
        return filtered
    except Exception as exc:
        _logger.exception("[TrafficMCP] failed to load tools: %s", exc)
        return []


def load_traffic_mcp_tools_sync() -> list[Any]:
    """Sync wrapper for load_traffic_mcp_tools."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(load_traffic_mcp_tools())

    import concurrent.futures

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, load_traffic_mcp_tools()).result()
