"""
ReAct Agent 核心类定义
ReAct 是一种经典的 Agent 工作模式：Reasoning（思考） + Acting（行动）
    1. LLM 根据用户问题，先「思考」应该调用什么工具
    2. 调用工具后拿到返回结果（「行动」）
    3. 再把结果喂给 LLM 继续思考下一步，直到 LLM 觉得可以给出最终答案

本模块的作用：
    - 把 4 个工具（RAG问答、天气查询、火车票查询、获取日期）注册给 Agent
    - 配置 LangGraph 的 MemorySaver 实现「同一线程内的短期记忆」（多轮对话时 LLM 记得前面说过什么）
    - 通过 system_prompt_inject 中间件把系统提示词 + 用户长期记忆注入到每次模型调用前
    - 对外暴露 execute_stream() 方法，以「流式」方式返回 LLM 的输出文字
"""
import uuid

from langchain_core.messages import AIMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import create_react_agent

from agent.tools.agent_tools import (
    get_current_date,
    get_tool_health,
    get_train_traffic,
    get_weather,
    rag_summarize,
)
from agent.tools.middleware import (
    system_prompt_inject,
    wrap_agent_tools,
)
from model.factory import chat_model
from utils.logger_handler import logger

_TOOL_LABELS = {
    "rag_summarize": "旅行知识库",
    "get_weather": "天气工具",
    "get_train_traffic": "交通工具",
    "get_current_date": "日期工具",
    "get_tool_health": "工具健康检查",
}

_TOOL_ACTIONS = {
    "rag_summarize": "检索旅行攻略与知识库资料",
    "get_weather": "查询目的地天气",
    "get_train_traffic": "查询火车/高铁车次",
    "get_current_date": "确认当前日期",
    "get_tool_health": "检查工具链可用性",
}


def _tool_label(tool_name: str) -> str:
    return _TOOL_LABELS.get(tool_name, tool_name)


def _tool_action(tool_name: str) -> str:
    return _TOOL_ACTIONS.get(tool_name, "调用辅助能力")


def _safe_result_summary(tool_name: str, content: object) -> str:
    text = str(content).strip().replace("\n", " ")
    if not text:
        return f"{_tool_label(tool_name)}已返回结果"
    if text.startswith("{") or text.startswith("["):
        return f"{_tool_label(tool_name)}已返回结构化结果"
    return text[:90] + ("..." if len(text) > 90 else "")


class ReactAgent:
    """
    ReAct Agent 封装类
    使用方式：
        agent = ReactAgent()
        for text in agent.execute_stream("北京天气如何", thread_id="会话ID"):
            print(text, end="")
    """

    def __init__(self):
        """
        初始化 ReAct Agent
        步骤：
            1. 定义可用的工具列表（共 4 个）
            2. 创建 MemorySaver，用于保存 LangGraph 内部对话状态（短期记忆）
            3. 调用 langgraph 提供的 create_react_agent 工厂函数组装出完整的 Agent
        """
        tools = [
            rag_summarize,
            get_weather,
            get_train_traffic,
            get_current_date,
            get_tool_health,
        ]

        self.checkpointer = MemorySaver()
        self.agent = create_react_agent(
            model=chat_model,
            tools=wrap_agent_tools(tools),
            state_modifier=system_prompt_inject,
            checkpointer=self.checkpointer,
        )

    def _base_input_and_config(self, query: str, thread_id: str, memory_context: str):
        trace_id = uuid.uuid4().hex[:12]
        input_dict = {
            "messages": [
                {"role": "user", "content": query},
            ]
        }
        config = {
            "configurable": {
                "thread_id": thread_id,
                "memory_context": memory_context,
                "trace_id": trace_id,
            }
        }
        return input_dict, config, trace_id

    def execute_stream_events(self, query: str, thread_id: str, memory_context: str = ""):
        """流式执行 Agent，并输出前端可消费的产品化事件。"""
        input_dict, config, trace_id = self._base_input_and_config(query, thread_id, memory_context)
        logger.info("[Agent请求] 链路ID=%s｜会话ID=%s｜开始处理", trace_id, thread_id)

        started_tool_calls: set[str] = set()
        tool_names_by_call_id: dict[str, str] = {}
        completed_tool_calls: set[str] = set()

        try:
            for chunk in self.agent.stream(
                input_dict,
                config=config,
                stream_mode="values",
            ):
                latest_message = chunk["messages"][-1]

                if isinstance(latest_message, AIMessage):
                    has_tool_calls = bool(latest_message.tool_calls)
                    for tool_call in latest_message.tool_calls or []:
                        call_id = str(tool_call.get("id") or "")
                        tool_name = str(tool_call.get("name") or "")
                        if not call_id or not tool_name or call_id in started_tool_calls:
                            continue
                        started_tool_calls.add(call_id)
                        tool_names_by_call_id[call_id] = tool_name
                        yield {
                            "event": "tool_status",
                            "data": {
                                "tool_name": tool_name,
                                "label": _tool_label(tool_name),
                                "action": _tool_action(tool_name),
                                "status": "running",
                            },
                        }

                    # 关键：收紧输出协议 —— 禁止把 Agent 的思考过程暴露给前端
                    # 判断依据：
                    #   - 有 tool_calls 时：AIMessage.content 通常是模型的内部推理文字
                    #     （例如"用户问了北京天气，我需要先调用 get_weather 工具"这一类思考），
                    #     这部分只给前端 tool_status 事件，思考文字本身直接丢弃。
                    #   - 没有 tool_calls 时：content 才是模型整理好的最终回答，
                    #     正常以 token 事件流式推给前端做打字机展示。
                    if latest_message.content and not has_tool_calls:
                        yield {
                            "event": "token",
                            "data": {"content": latest_message.content.strip() + "\n"},
                        }
                    continue

                if isinstance(latest_message, ToolMessage):
                    call_id = str(latest_message.tool_call_id or "")
                    if not call_id or call_id in completed_tool_calls:
                        continue
                    completed_tool_calls.add(call_id)
                    tool_name = str(getattr(latest_message, "name", None) or tool_names_by_call_id.get(call_id) or "tool")
                    yield {
                        "event": "tool_status",
                        "data": {
                            "tool_name": tool_name,
                            "label": _tool_label(tool_name),
                            "action": _tool_action(tool_name),
                            "status": "done",
                            "summary": _safe_result_summary(tool_name, latest_message.content),
                        },
                    }
        finally:
            logger.info("[Agent请求] 链路ID=%s｜会话ID=%s｜处理结束", trace_id, thread_id)

    def execute_stream(self, query: str, thread_id: str, memory_context: str = ""):
        """
        流式执行 Agent 并逐段返回 LLM 输出的文字（用于前端打字机效果）。

        注意：与 execute_stream_events 一样遵循「收紧输出协议」——
        有 tool_calls 的 AIMessage（思考过程）不输出文字，只在最终整理回答时才吐出 token。
        """
        input_dict, config, trace_id = self._base_input_and_config(query, thread_id, memory_context)
        logger.info("[Agent请求] 链路ID=%s｜会话ID=%s｜开始处理", trace_id, thread_id)

        try:
            for chunk in self.agent.stream(
                input_dict,
                config=config,
                stream_mode="values",
            ):
                latest_message = chunk["messages"][-1]
                if isinstance(latest_message, AIMessage) and latest_message.content:
                    has_tool_calls = bool(latest_message.tool_calls)
                    if not has_tool_calls:
                        yield latest_message.content.strip() + "\n"
        finally:
            logger.info("[Agent请求] 链路ID=%s｜会话ID=%s｜处理结束", trace_id, thread_id)


if __name__ == "__main__":
    """
    直接运行此文件可以在本地做快速测试：
    不用启动 FastAPI 服务，直接在终端里看到 Agent 流式输出的效果
    """
    agent = ReactAgent()

    # 注意：thread_id 随便写一个即可，只要同一次对话保持一致
    for chunk in agent.execute_stream("北京天气如何", thread_id="local-user:demo-session"):
        print(chunk, end="", flush=True)
