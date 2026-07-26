"""Agent 工具包装模块。"""

import datetime
from langchain_core.tools import tool
from rag.rag_service import RagSummarizeService
from agent.tools.Traffic_Tool import get_train_traffic
from agent.tools.Weather_Tool import get_weather
from agent.tools.tool_health import ToolHealth, check_all_tool_health, register_tool_health


_rag_instance: RagSummarizeService | None = None


def _get_rag() -> RagSummarizeService:
    """获取 RAG 服务单例（懒初始化）。"""
    global _rag_instance
    if _rag_instance is None:
        _rag_instance = RagSummarizeService()
    return _rag_instance


def _check_rag_health() -> ToolHealth:
    if _rag_instance is None:
        return ToolHealth(tool="rag_summarize", ok=True, message="RAG 服务待首次调用时懒初始化")
    return ToolHealth(tool="rag_summarize", ok=True, message="RAG 服务已初始化")


def _check_current_date_health() -> ToolHealth:
    return ToolHealth(tool="get_current_date", ok=True, message="系统日期工具可用")


register_tool_health("rag_summarize", _check_rag_health)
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
def rag_summarize(query: str) -> str:
    """调用 RAG 服务从向量知识库中检索相关资料并生成摘要回答。"""
    return _get_rag().rag_summarize(query)


@tool
def get_current_date() -> str:
    """获取当前系统日期，并以 YYYY-MM-DD 字符串格式返回。"""
    return datetime.date.today().strftime("%Y-%m-%d")
