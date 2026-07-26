"""Agent 中间件模块。"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from langchain_core.messages import BaseMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from langchain_core.tools.structured import StructuredTool

from utils.logger_handler import logger
from utils.prompt_loader import load_system_prompts
from agent.tools.tool_runtime import (
    arun_tool_with_monitoring,
    get_trace_id,
    run_tool_with_monitoring,
)


def system_prompt_inject(state: dict[str, Any], config: RunnableConfig | None = None) -> Sequence[BaseMessage]:
    """模型调用前的中间件：注入系统提示词 + 记忆上下文。"""
    messages = state["messages"]
    configurable = (config or {}).get("configurable", {})
    trace_id = str(configurable.get("trace_id") or "no-trace")
    logger.info("[模型调用] 链路ID=%s｜准备调用模型｜消息数=%s", trace_id, len(messages))

    if messages:
        latest_message = messages[-1]
        content = getattr(latest_message, "content", str(latest_message))
        logger.debug(
            "[模型调用] 链路ID=%s｜最新消息类型=%s｜内容=%s",
            trace_id,
            type(latest_message).__name__,
            str(content).strip(),
        )

    memory_context = configurable.get("memory_context", "")

    prompt_parts = [load_system_prompts()]
    if memory_context:
        prompt_parts.append(memory_context)

    return [SystemMessage(content="\n\n".join(prompt_parts)), *messages]


def wrap_agent_tool(tool: BaseTool) -> BaseTool:
    """给单个工具包一层日志监控中间件。"""

    def wrapped_func(config: RunnableConfig | None = None, **kwargs: Any) -> Any:
        trace_id = get_trace_id(config)
        return run_tool_with_monitoring(
            tool_name=tool.name,
            trace_id=trace_id,
            kwargs=kwargs,
            call=lambda: tool.invoke(kwargs, config=config),
        )

    async def wrapped_coroutine(config: RunnableConfig | None = None, **kwargs: Any) -> Any:
        trace_id = get_trace_id(config)
        return await arun_tool_with_monitoring(
            tool_name=tool.name,
            trace_id=trace_id,
            kwargs=kwargs,
            call=lambda: tool.ainvoke(kwargs, config=config),
        )

    return StructuredTool.from_function(
        func=wrapped_func,
        coroutine=wrapped_coroutine,
        name=tool.name,
        description=tool.description,
        args_schema=tool.args_schema,
        return_direct=tool.return_direct,
        response_format=tool.response_format,
    )


def wrap_agent_tools(tools: Sequence[BaseTool]) -> list[BaseTool]:
    """批量包装工具。"""
    return [wrap_agent_tool(tool) for tool in tools]
