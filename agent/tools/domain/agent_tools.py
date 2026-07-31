"""Agent 工具包装模块。"""

import datetime

from langchain_core.tools import tool

from agent.tools.domain.traffic import get_train_traffic
from agent.tools.domain.weather import get_weather
from agent.tools.runtime.tool_health import ToolHealth, check_all_tool_health, register_tool_health


def _check_current_date_health() -> ToolHealth:
    return ToolHealth(tool="get_current_date", ok=True, message="系统日期工具可用")


register_tool_health("get_current_date", _check_current_date_health)


@tool
def get_tool_health() -> str:
    """查看当前 Agent 工具链的本地健康状态。"""
    health_items = check_all_tool_health()
    return "\n".join(
        f"{item.tool}: {'正常' if item.ok else '异常'} - {item.message}"
        for item in health_items
    )


@tool
def get_current_date() -> str:
    """获取当前系统日期，并以 YYYY-MM-DD 字符串格式返回。"""
    return datetime.date.today().strftime("%Y-%m-%d")
