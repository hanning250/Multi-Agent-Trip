"""和风天气 MCP Server（stdio）。

供交通天气 Agent 通过 MultiServerMCPClient 挂载。
勿向 stdout 打印日志，以免破坏 JSON-RPC。
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

# 保证以脚本方式启动时也能 import 项目包
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

logging.basicConfig(stream=sys.stderr, level=logging.INFO)
_logger = logging.getLogger("mcp.weather")

from mcp.server.fastmcp import FastMCP  # noqa: E402

from agent.tools.domain.weather import query_weather  # noqa: E402

mcp = FastMCP("qweather-mcp")


@mcp.tool()
def get_weather(city: str) -> str:
    """查询指定城市未来三天的天气预报。

    Args:
        city: 标准城市名称，例如「北京」「杭州」。
    """
    _logger.info("[weather-mcp] get_weather city=%s", city)
    return query_weather(city)


if __name__ == "__main__":
    mcp.run(transport="stdio")
