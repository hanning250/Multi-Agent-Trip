"""Unit tests for traffic MCP loader helpers (no live MCP processes)."""

from agent.mcp.traffic import (
    TRAFFIC_MCP_ALLOWLIST,
    build_traffic_mcp_client_config,
    filter_traffic_mcp_tools,
)


class _ToolStub:
    def __init__(self, name: str):
        self.name = name


def test_allowlist_keeps_weather_and_train_only():
    tools = [
        _ToolStub("get_weather"),
        _ToolStub("get_train_traffic"),
        _ToolStub("maps_weather"),
        _ToolStub("unrelated"),
    ]
    kept = filter_traffic_mcp_tools(tools)
    assert {t.name for t in kept} == {"get_weather", "get_train_traffic"}
    assert "maps_weather" not in TRAFFIC_MCP_ALLOWLIST


def test_build_traffic_mcp_client_config_has_two_stdio_servers():
    cfg = build_traffic_mcp_client_config()
    assert set(cfg.keys()) == {"weather", "train"}
    assert cfg["weather"]["transport"] == "stdio"
    assert cfg["train"]["transport"] == "stdio"
    assert cfg["weather"]["args"][0].endswith("weather_server.py")
    assert cfg["train"]["args"][0].endswith("train_server.py")
