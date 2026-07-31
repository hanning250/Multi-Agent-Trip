"""Unit tests for traffic_weather expert parsing helpers (no live LLM)."""

import json

from langchain_core.messages import AIMessage, ToolMessage


def test_normalize_facts_defaults():
    from agent.experts.traffic_weather import normalize_facts

    facts = normalize_facts(None)
    assert facts == {"weather": [], "trains": [], "as_of_date": "", "errors": []}


def test_normalize_facts_valid_shape():
    from agent.experts.traffic_weather import normalize_facts

    raw = {
        "weather": [{"city": "北京", "summary": "晴"}],
        "trains": [{"from": "上海", "to": "杭州", "date": "2026-08-01", "items": []}],
        "as_of_date": "2026-08-01",
        "errors": [{"tool": "get_weather", "message": "timeout"}],
    }
    facts = normalize_facts(raw)
    assert facts["weather"][0]["city"] == "北京"
    assert facts["trains"][0]["from"] == "上海"
    assert facts["as_of_date"] == "2026-08-01"
    assert len(facts["errors"]) == 1


def test_extract_json_object_from_fence():
    from agent.experts.traffic_weather import extract_json_object

    text = '说明\n```json\n{"weather": [], "trains": []}\n```'
    parsed = extract_json_object(text)
    assert parsed == {"weather": [], "trains": []}


def test_parse_facts_from_content():
    from agent.experts.traffic_weather import parse_facts_from_content

    payload = {
        "weather": [{"city": "北京", "dates": "2026-08-01", "summary": "多云"}],
        "trains": [],
        "as_of_date": "2026-08-01",
        "errors": [],
    }
    facts = parse_facts_from_content(json.dumps(payload, ensure_ascii=False))
    assert facts["weather"][0]["city"] == "北京"
    assert facts["as_of_date"] == "2026-08-01"


def test_get_current_traffic_weather_goal_prefers_pending():
    from agent.experts.traffic_weather import get_current_traffic_weather_goal

    steps = [
        {"id": "1", "goal": "查偏好", "assignee": "preference", "status": "done"},
        {"id": "2", "goal": "查杭州天气", "assignee": "traffic_weather", "status": "pending"},
        {"id": "3", "goal": "旧目标", "assignee": "traffic_weather", "status": "done"},
    ]
    assert get_current_traffic_weather_goal(steps) == "查杭州天气"


def test_collect_tool_events_running_and_done():
    from agent.experts.traffic_weather import collect_tool_events

    messages = [
        AIMessage(
            content="",
            tool_calls=[{"id": "call-1", "name": "get_weather", "args": {"city": "北京"}}],
        ),
        ToolMessage(content="晴 25°C", tool_call_id="call-1", name="get_weather"),
        AIMessage(content='{"weather": [], "trains": [], "as_of_date": "", "errors": []}'),
    ]
    events = collect_tool_events(messages)
    assert len(events) == 2
    assert events[0]["status"] == "running"
    assert events[0]["tool_name"] == "get_weather"
    assert events[1]["status"] == "done"
    assert "summary" in events[1]


def test_hydrate_facts_from_tool_messages():
    from agent.experts.traffic_weather import hydrate_facts_from_tool_messages, normalize_facts

    messages = [
        AIMessage(
            content="",
            tool_calls=[{"id": "call-1", "name": "get_weather", "args": {"city": "北京"}}],
        ),
        ToolMessage(
            content="城市北京未来三天天气预报：晴",
            tool_call_id="call-1",
            name="get_weather",
        ),
    ]
    facts = hydrate_facts_from_tool_messages(normalize_facts(None), messages)
    assert facts["weather"]
    assert facts["weather"][0]["city"] == "北京"


def test_extract_city_hint_from_query():
    from agent.experts.traffic_weather import extract_city_hint

    assert extract_city_hint("北京明天天气怎么样") == "北京"
    assert extract_city_hint("去杭州市玩三天") == "杭州"
    assert extract_city_hint("随便问问") == ""


def test_weather_only_skips_train_tool_selection():
    from agent.experts.traffic_weather import _is_weather_only_query

    assert _is_weather_only_query("北京明天天气怎么样", "查询天气") is True
    assert _is_weather_only_query("北京到上海高铁", "查车次") is False
