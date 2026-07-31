"""Tests for itinerary tool budget and map cache (P0)."""

from __future__ import annotations

from unittest.mock import patch

from langchain_core.tools import StructuredTool


def test_tool_budget_blocks_after_limit():
    from agent.tools.runtime.tool_budget import (
        TOOL_BUDGET_EXCEEDED_MSG,
        clear_tool_budget,
        get_tool_budget_usage,
        reset_tool_budget,
        try_consume_tool_budget,
    )

    key = "test-budget-limit"
    reset_tool_budget(key, 2)
    config = {"configurable": {"tool_budget_key": key}}

    assert try_consume_tool_budget(config) is None
    assert try_consume_tool_budget(config) is None
    blocked = try_consume_tool_budget(config)
    assert blocked == TOOL_BUDGET_EXCEEDED_MSG
    used, limit = get_tool_budget_usage(key)
    assert used == 2
    assert limit == 2
    clear_tool_budget(key)


def test_tool_budget_skipped_without_key():
    from agent.tools.runtime.tool_budget import try_consume_tool_budget

    assert try_consume_tool_budget(None) is None
    assert try_consume_tool_budget({"configurable": {}}) is None


def test_map_cache_key_normalizes_whitespace_and_case():
    from agent.tools.runtime.map_cache import build_map_cache_key

    k1 = build_map_cache_key("maps_text_search", {"keywords": "西湖  花港", "city": "杭州"})
    k2 = build_map_cache_key("maps_text_search", {"keywords": "西湖 花港", "city": "杭州"})
    k3 = build_map_cache_key("MAPS_TEXT_SEARCH", {"city": "杭州", "keywords": "西湖 花港"})
    assert k1 == k2 == k3
    assert k1.startswith("map:cache:")


def test_map_cache_not_for_weather_tools():
    from agent.tools.runtime.map_cache import is_map_cacheable_tool

    assert is_map_cacheable_tool("maps_text_search") is True
    assert is_map_cacheable_tool("maps_search_detail") is True
    assert is_map_cacheable_tool("maps_weather") is False
    assert is_map_cacheable_tool("query_weather") is False


def test_wrap_tool_respects_budget():
    from agent.tools.runtime.middleware import wrap_agent_tool
    from agent.tools.runtime.tool_budget import (
        TOOL_BUDGET_EXCEEDED_MSG,
        clear_tool_budget,
        reset_tool_budget,
    )

    calls: list[str] = []

    def search(keywords: str) -> str:
        calls.append(keywords)
        return f"ok:{keywords}"

    tool = StructuredTool.from_function(
        func=search,
        name="maps_text_search",
        description="search",
    )
    wrapped = wrap_agent_tool(tool, enable_map_cache=False)
    key = "wrap-budget"
    reset_tool_budget(key, 1)
    config = {"configurable": {"tool_budget_key": key}}

    assert wrapped.invoke({"keywords": "西湖"}, config=config) == "ok:西湖"
    assert wrapped.invoke({"keywords": "灵隐"}, config=config) == TOOL_BUDGET_EXCEEDED_MSG
    assert calls == ["西湖"]
    clear_tool_budget(key)


def test_wrap_tool_map_cache_hit_skips_underlying_and_budget():
    from agent.tools.runtime.middleware import wrap_agent_tool
    from agent.tools.runtime.tool_budget import (
        clear_tool_budget,
        get_tool_budget_usage,
        reset_tool_budget,
    )

    calls: list[str] = []

    def search(keywords: str) -> str:
        calls.append(keywords)
        return f"live:{keywords}"

    tool = StructuredTool.from_function(
        func=search,
        name="maps_text_search",
        description="search",
    )
    wrapped = wrap_agent_tool(tool, enable_map_cache=True)
    key = "wrap-cache"
    reset_tool_budget(key, 1)
    config = {"configurable": {"tool_budget_key": key}}

    with (
        patch("agent.tools.runtime.middleware.get_cached_map_result", return_value="cached:西湖") as get_cache,
        patch("agent.tools.runtime.middleware.set_cached_map_result") as set_cache,
    ):
        result = wrapped.invoke({"keywords": "西湖"}, config=config)
        assert result == "cached:西湖"
        get_cache.assert_called_once()
        set_cache.assert_not_called()
        assert calls == []
        used, _ = get_tool_budget_usage(key)
        assert used == 0

    clear_tool_budget(key)


def test_wrap_tool_map_cache_set_on_miss():
    from agent.tools.runtime.middleware import wrap_agent_tool
    from agent.tools.runtime.tool_budget import clear_tool_budget, reset_tool_budget

    def search(keywords: str) -> str:
        return f"live:{keywords}"

    tool = StructuredTool.from_function(
        func=search,
        name="maps_text_search",
        description="search",
    )
    wrapped = wrap_agent_tool(tool, enable_map_cache=True)
    key = "wrap-cache-miss"
    reset_tool_budget(key, 10)
    config = {"configurable": {"tool_budget_key": key}}

    with (
        patch("agent.tools.runtime.middleware.get_cached_map_result", return_value=None),
        patch("agent.tools.runtime.middleware.set_cached_map_result") as set_cache,
        patch("agent.tools.runtime.middleware.run_tool_with_monitoring", side_effect=lambda **kw: kw["call"]()),
    ):
        result = wrapped.invoke({"keywords": "西湖"}, config=config)
        assert result == "live:西湖"
        set_cache.assert_called_once()
        args, _ = set_cache.call_args
        assert args[0] == "maps_text_search"
        assert args[2] == "live:西湖"

    clear_tool_budget(key)


def test_checkpoint_ttl_is_seven_days():
    from utils.config_handler import memory_conf

    ttl = int((memory_conf.get("checkpoint") or {}).get("ttl_seconds") or 0)
    assert ttl == 604800


def test_itinerary_max_tool_calls_from_config():
    from agent.tools.runtime.tool_budget import get_itinerary_max_tool_calls

    assert get_itinerary_max_tool_calls() == 8
