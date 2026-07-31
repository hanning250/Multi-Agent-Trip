"""Agent 工具中间件：监控日志、async MCP 桥接、工具预算、地图缓存。"""

from __future__ import annotations

import asyncio
import concurrent.futures
from collections.abc import Sequence
from typing import Any

from langchain_core.runnables import RunnableConfig, ensure_config
from langchain_core.tools import BaseTool
from langchain_core.tools.structured import StructuredTool

from agent.tools.runtime.map_cache import get_cached_map_result, set_cached_map_result
from agent.tools.runtime.tool_budget import try_consume_tool_budget
from agent.tools.runtime.tool_runtime import (
    arun_tool_with_monitoring,
    get_trace_id,
    run_tool_with_monitoring,
)


def _run_coro_sync(coro: Any) -> Any:
    """Run an async coroutine from sync code (including inside a running loop)."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


def _is_async_only_tool(tool: BaseTool) -> bool:
    """MCP-adapted StructuredTools often expose coroutine but no sync func."""
    has_coro = getattr(tool, "coroutine", None) is not None
    has_func = getattr(tool, "func", None) is not None
    return has_coro and not has_func


def normalize_tool_output(result: Any) -> Any:
    """Normalize MCP content blocks / content_and_artifact tuples to plain content."""
    if isinstance(result, tuple) and len(result) == 2:
        return normalize_tool_output(result[0])
    if isinstance(result, list):
        parts: list[str] = []
        for item in result:
            if isinstance(item, dict) and "text" in item:
                parts.append(str(item.get("text") or ""))
            elif isinstance(item, str):
                parts.append(item)
            else:
                parts.append(str(item))
        return "\n".join(p for p in parts if p).strip() or str(result)
    return result


def invoke_tool_sync(tool: BaseTool, kwargs: dict[str, Any], config: RunnableConfig | None) -> Any:
    """Invoke a tool synchronously, bridging async-only MCP tools when needed."""
    if _is_async_only_tool(tool):
        raw = _run_coro_sync(tool.ainvoke(kwargs, config=config))
    else:
        try:
            raw = tool.invoke(kwargs, config=config)
        except NotImplementedError:
            raw = _run_coro_sync(tool.ainvoke(kwargs, config=config))
    return normalize_tool_output(raw)


async def invoke_tool_async(
    tool: BaseTool,
    kwargs: dict[str, Any],
    config: RunnableConfig | None,
) -> Any:
    raw = await tool.ainvoke(kwargs, config=config)
    return normalize_tool_output(raw)


def wrap_agent_tool(tool: BaseTool, *, enable_map_cache: bool = False) -> BaseTool:
    """给单个工具包一层日志监控中间件（可选地图缓存 + 工具预算）。"""

    def wrapped_func(**kwargs: Any) -> Any:
        # ensure_config() picks up RunnableConfig injected by LangChain/LangGraph.
        config: RunnableConfig | None = ensure_config()
        # Cache hits are free: do not consume itinerary tool budget.
        if enable_map_cache:
            cached = get_cached_map_result(tool.name, kwargs)
            if cached is not None:
                return cached

        blocked = try_consume_tool_budget(config)
        if blocked:
            return blocked

        trace_id = get_trace_id(config)

        def _call() -> Any:
            result = invoke_tool_sync(tool, kwargs, config)
            if enable_map_cache:
                set_cached_map_result(tool.name, kwargs, result)
            return result

        return run_tool_with_monitoring(
            tool_name=tool.name,
            trace_id=trace_id,
            kwargs=kwargs,
            call=_call,
        )

    async def wrapped_coroutine(**kwargs: Any) -> Any:
        config: RunnableConfig | None = ensure_config()
        if enable_map_cache:
            cached = get_cached_map_result(tool.name, kwargs)
            if cached is not None:
                return cached

        blocked = try_consume_tool_budget(config)
        if blocked:
            return blocked

        trace_id = get_trace_id(config)

        async def _call() -> Any:
            result = await invoke_tool_async(tool, kwargs, config)
            if enable_map_cache:
                set_cached_map_result(tool.name, kwargs, result)
            return result

        return await arun_tool_with_monitoring(
            tool_name=tool.name,
            trace_id=trace_id,
            kwargs=kwargs,
            call=_call,
        )

    # Always expose a sync func. Do not inherit MCP content_and_artifact —
    # wrapped outputs are normalized to plain content strings.
    return StructuredTool.from_function(
        func=wrapped_func,
        coroutine=wrapped_coroutine,
        name=tool.name,
        description=tool.description,
        args_schema=tool.args_schema,
        return_direct=bool(getattr(tool, "return_direct", False)),
        response_format="content",
    )


def wrap_agent_tools(
    tools: Sequence[BaseTool],
    *,
    enable_map_cache: bool = False,
) -> list[BaseTool]:
    """批量包装工具。"""
    return [wrap_agent_tool(tool, enable_map_cache=enable_map_cache) for tool in tools]
