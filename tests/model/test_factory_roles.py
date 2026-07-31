# tests/model/test_factory_roles.py
import os
import pytest

@pytest.fixture(autouse=True)
def dashscope_env(monkeypatch):
    monkeypatch.setenv("DASHSCOPE_API_KEY", "sk-test")
    monkeypatch.setenv("DASHSCOPE_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")

def test_get_chat_model_returns_configured_model_name():
    from model.factory import get_chat_model
    m = get_chat_model("traffic_weather")
    assert "qwen-plus-2025-07-28" in (m.model_name or getattr(m, "model", ""))
