"""ReAct Agent 核心类定义。"""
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
    """ReAct Agent 封装类。"""

    def __init__(self):
        """初始化 ReAct Agent。"""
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
        """流式执行 Agent 并逐段返回 LLM 输出的文字。"""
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
    agent = ReactAgent()

    for chunk in agent.execute_stream("北京天气如何", thread_id="local-user:demo-session"):
        print(chunk, end="", flush=True)
