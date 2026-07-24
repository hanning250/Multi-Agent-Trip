"""
Agent 工具包装模块。

本模块的作用：将底层的 RAG 检索、天气查询、火车票查询、获取日期等独立函数，
用 LangChain 的 @tool 装饰器包装起来，使得 Agent（智能体）可以像调用工具一样
直接使用这些能力。

为什么需要这一层包装？
- LangChain 的 Agent 需要"工具"对象才能调用外部能力，普通 Python 函数无法直接被 Agent 识别。
- @tool 装饰器会自动解析函数签名（参数、返回值、文档字符串），转换成 Agent 可用的 Schema。
- 这样 Agent 在思考"我需要查天气吗？"时，可以直接调用 get_weather 这个工具。

使用方式：
    把本模块导出的函数（如 rag_summarize、get_current_date）加入 Agent 的 tools 列表即可。
"""

import datetime
from langchain_core.tools import tool
from rag.rag_service import RagSummarizeService
from agent.tools.Traffic_Tool import get_train_traffic
from agent.tools.Weather_Tool import get_weather
from agent.tools.tool_health import ToolHealth, check_all_tool_health, register_tool_health


# 【懒加载 RAG 服务】
# 为什么不在模块级直接 rag = RagSummarizeService() 了？
#   - 旧写法：只要有人 `import agent.tools.agent_tools`，就会立刻加载嵌入模型、
#     连接 Chroma 向量库、初始化 HybridRetriever…整个过程可能要几秒到十几秒。
#   - 新写法：只有在第一次调用 rag_summarize 工具时才真正创建实例，
#     这样「启动配置校验」就可以在任何重组件初始化之前跑起来。
_rag_instance: RagSummarizeService | None = None


def _get_rag() -> RagSummarizeService:
    """
    获取 RAG 服务单例（懒初始化）。

    首次调用会创建 RagSummarizeService 实例并缓存在模块级变量中；
    后续调用直接返回同一实例，避免重复加载向量库。
    """
    global _rag_instance
    if _rag_instance is None:
        _rag_instance = RagSummarizeService()
    return _rag_instance


def _check_rag_health() -> ToolHealth:
    # 健康检查只做"低成本判断"：如果懒实例已经创建，就认为 RAG 初始化 OK；
    # 如果还没创建，则按"配置已就绪、待首次调用时初始化"处理，不报错。
    if _rag_instance is None:
        return ToolHealth(tool="rag_summarize", ok=True, message="RAG 服务待首次调用时懒初始化")
    return ToolHealth(tool="rag_summarize", ok=True, message="RAG 服务已初始化")


def _check_current_date_health() -> ToolHealth:
    return ToolHealth(tool="get_current_date", ok=True, message="系统日期工具可用")


register_tool_health("rag_summarize", _check_rag_health)
register_tool_health("get_current_date", _check_current_date_health)


@tool
def get_tool_health() -> str:
    """
    查看当前 Agent 工具链的本地健康状态。

    该工具只检查本地配置和依赖初始化状态，不会主动请求第三方 API。
    适合在排查工具不可用、凭证缺失、RAG 初始化异常时调用。
    """
    health_items = check_all_tool_health()
    return "\n".join(
        f"{item.tool}: {'正常' if item.ok else '异常'} - {item.message}"
        for item in health_items
    )


@tool
def rag_summarize(query: str) -> str:
    """
    调用 RAG 服务从向量知识库中检索相关资料并生成摘要回答。

    什么是 RAG？
    RAG（Retrieval-Augmented Generation，检索增强生成）的思路是：
    先从用户自有知识库（本项目用的是向量数据库）中搜出和问题相关的文本段落，
    再把这些段落连同用户问题一起交给大模型，让大模型基于"真实资料"来回答，
    从而减少大模型的"幻觉"（瞎编内容）。

    为什么要包装成工具？
    Agent 在遇到"需要查询资料"的问题时，可以自主决定是否调用本工具，
    而不是每次都硬编码走 RAG 流程。

    参数:
        query: 用户的问题字符串，例如"上海迪士尼有哪些必玩项目？"。
               该字符串会被转换为向量后去知识库中做相似度检索。

    返回:
        str: 大模型根据检索到的相关资料整理出来的摘要回答。
             如果知识库中没有相关内容，通常会返回"未找到相关资料"之类的提示。
    """
    # 调用懒加载的 RAG 服务实例：第一次调用时会真正初始化向量库/嵌入模型
    # 这里只做薄封装，不修改逻辑，让 Agent 工具层保持简单
    return _get_rag().rag_summarize(query)


@tool
def get_current_date() -> str:
    """
    获取当前系统日期，并以 "YYYY-MM-DD" 字符串格式返回。

    为什么 Agent 需要这个工具？
    大模型的知识有"截止日期"，它并不一定知道今天真实是几号。
    例如用户问"明天北京到上海的高铁"，Agent 需要先知道"今天是几号"才能算出"明天是几号"，
    这时就需要调用本工具获取真实的当前日期，而不是依赖模型自己猜测。

    参数:
        无。

    返回:
        str: 当前日期，格式为 "YYYY-MM-DD"，例如 "2026-07-24"。
    """
    # datetime.date.today() 返回的是 date 对象（例如 datetime.date(2026, 7, 24)）
    # strftime("%Y-%m-%d") 把它格式化成人类友好的字符串，方便 Agent 后续处理（比如填到火车票查询参数里）
    return datetime.date.today().strftime("%Y-%m-%d")
