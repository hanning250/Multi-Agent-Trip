"""Tests for async-only MCP tool sync bridging in middleware."""

from __future__ import annotations

import pytest
from langchain_core.tools import StructuredTool


def test_invoke_tool_sync_bridges_async_only_tool():
    from agent.tools.runtime.middleware import invoke_tool_sync, wrap_agent_tool

    async def async_weather(city: str) -> str:
        return f"城市{city}未来三天天气预报：晴"

    mcp_like = StructuredTool.from_function(
        coroutine=async_weather,
        name="get_weather",
        description="query weather",
    )
    assert mcp_like.func is None
    assert mcp_like.coroutine is not None

    with pytest.raises(NotImplementedError):
        mcp_like.invoke({"city": "北京"})

    wrapped = wrap_agent_tool(mcp_like)
    result = wrapped.invoke({"city": "北京"})
    assert "北京" in str(result)
    assert "天气" in str(result) or "晴" in str(result)

    direct = invoke_tool_sync(mcp_like, {"city": "杭州"}, config=None)
    assert "杭州" in str(direct)


def test_normalize_tool_output_content_blocks():
    from agent.tools.runtime.middleware import normalize_tool_output

    assert normalize_tool_output([{"type": "text", "text": "晴 25C"}]) == "晴 25C"
    assert normalize_tool_output(("正文", {"raw": 1})) == "正文"
