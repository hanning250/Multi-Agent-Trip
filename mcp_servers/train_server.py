"""阿里云火车票 MCP Server（stdio）。

供交通天气 Agent 通过 MultiServerMCPClient 挂载。
勿向 stdout 打印日志，以免破坏 JSON-RPC。
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

logging.basicConfig(stream=sys.stderr, level=logging.INFO)
_logger = logging.getLogger("mcp.train")

from mcp.server.fastmcp import FastMCP  # noqa: E402

from agent.tools.domain.traffic import query_train_traffic  # noqa: E402

mcp = FastMCP("train-mcp")


@mcp.tool()
def get_train_traffic(
    start_city: str,
    end_city: str,
    departure_date: str = "",
    transport_type: str = "",
) -> str:
    """查询两个城市之间的实时火车票/高铁车次信息。

    Args:
        start_city: 出发城市。
        end_city: 目的城市。
        departure_date: 出发日期 YYYY-MM-DD；空字符串表示今天。
        transport_type: 空字符串、火车 或 高铁。
    """
    _logger.info(
        "[train-mcp] get_train_traffic %s->%s date=%s type=%s",
        start_city,
        end_city,
        departure_date,
        transport_type,
    )
    return query_train_traffic(
        start_city=start_city,
        end_city=end_city,
        departure_date=departure_date,
        transport_type=transport_type,
    )


if __name__ == "__main__":
    mcp.run(transport="stdio")
