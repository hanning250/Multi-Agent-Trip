from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from langchain_core.messages import BaseMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from langchain_core.tools.structured import StructuredTool

from utils.logger_handler import logger
from utils.prompt_loader import load_system_prompts


def system_prompt_inject(state: dict[str, Any], config: RunnableConfig | None = None) -> Sequence[BaseMessage]:
    messages = state["messages"]
    logger.info(f"[log_before_model]即将调用模型，带有{len(messages)}条消息。")

    if messages:
        latest_message = messages[-1]
        content = getattr(latest_message, "content", str(latest_message))
        logger.debug(f"[log_before_model]{type(latest_message).__name__} | {str(content).strip()}")

    configurable = (config or {}).get("configurable", {})
    memory_context = configurable.get("memory_context", "")
    prompt_parts = [load_system_prompts()]
    if memory_context:
        prompt_parts.append(memory_context)

    return [SystemMessage(content="\n\n".join(prompt_parts)), *messages]


def wrap_agent_tool(tool: BaseTool) -> BaseTool:
    def wrapped_func(config: RunnableConfig | None = None, **kwargs: Any) -> Any:
        logger.info(f"[tool monitor]执行工具：{tool.name}")
        logger.info(f"[tool monitor]传入参数：{kwargs}")

        try:
            result = tool.invoke(kwargs, config=config)
            logger.info(f"[tool monitor]工具{tool.name}调用成功")
            return result
        except Exception as exc:
            logger.error(f"工具{tool.name}调用失败，原因：{str(exc)}")
            raise

    async def wrapped_coroutine(config: RunnableConfig | None = None, **kwargs: Any) -> Any:
        logger.info(f"[tool monitor]执行工具：{tool.name}")
        logger.info(f"[tool monitor]传入参数：{kwargs}")

        try:
            result = await tool.ainvoke(kwargs, config=config)
            logger.info(f"[tool monitor]工具{tool.name}调用成功")
            return result
        except Exception as exc:
            logger.error(f"工具{tool.name}调用失败，原因：{str(exc)}")
            raise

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
    return [wrap_agent_tool(tool) for tool in tools]