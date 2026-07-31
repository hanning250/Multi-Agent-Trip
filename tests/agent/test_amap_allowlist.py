"""Unit tests for Amap MCP P0 allowlist filter (no live MCP)."""


class _ToolStub:
    def __init__(self, name: str):
        self.name = name


def test_filter_drops_weather():
    from agent.mcp.amap import AMAP_P0_ALLOWLIST, filter_amap_tools

    kept = filter_amap_tools([_ToolStub("maps_text_search"), _ToolStub("maps_weather")])
    assert [t.name for t in kept] == ["maps_text_search"]
    assert "maps_weather" not in AMAP_P0_ALLOWLIST


def test_filter_keeps_all_p0_tools():
    from agent.mcp.amap import AMAP_P0_ALLOWLIST, filter_amap_tools

    tools = [_ToolStub(name) for name in sorted(AMAP_P0_ALLOWLIST)]
    kept = filter_amap_tools(tools)
    assert {t.name for t in kept} == AMAP_P0_ALLOWLIST


def test_filter_drops_non_p0_tools():
    from agent.mcp.amap import filter_amap_tools

    kept = filter_amap_tools([
        _ToolStub("maps_text_search"),
        _ToolStub("maps_geocode"),
        _ToolStub("unknown_tool"),
    ])
    assert [t.name for t in kept] == ["maps_text_search"]


def test_filter_drops_weather_aliases():
    from agent.mcp.amap import filter_amap_tools

    kept = filter_amap_tools([
        _ToolStub("amap_maps_weather"),
        _ToolStub("maps_weather_forecast"),
        _ToolStub("maps_direction_walking"),
    ])
    assert [t.name for t in kept] == ["maps_direction_walking"]


def test_filter_accepts_prefixed_alias():
    from agent.mcp.amap import filter_amap_tools

    kept = filter_amap_tools([_ToolStub("amap_maps_text_search")])
    assert len(kept) == 1
    assert kept[0].name == "amap_maps_text_search"


def test_load_amap_tools_without_key_returns_empty(monkeypatch):
    from agent.mcp import amap

    monkeypatch.delenv("AMAP_MAPS_API_KEY", raising=False)
    import asyncio

    tools = asyncio.run(amap.load_amap_tools())
    assert tools == []
