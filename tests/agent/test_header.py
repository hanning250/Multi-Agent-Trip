"""Unit tests for Header JSON parsing and loop limit."""

import json

import pytest


def test_extract_header_json_plain():
    from agent.supervisor.header import extract_header_json

    raw = json.dumps({"plan_steps": [], "next": "writer"})
    parsed = extract_header_json(raw)
    assert parsed is not None
    assert parsed["next"] == "writer"


def test_extract_header_json_fenced():
    from agent.supervisor.header import extract_header_json

    raw = '说明\n```json\n{"plan_steps": [], "next": "end"}\n```'
    parsed = extract_header_json(raw)
    assert parsed is not None
    assert parsed["next"] == "end"


def test_extract_header_json_embedded():
    from agent.supervisor.header import extract_header_json

    raw = '前缀 {"plan_steps": [{"id":"1","goal":"g","assignee":"preference","status":"pending"}], "next": "preference"} 后缀'
    parsed = extract_header_json(raw)
    assert parsed is not None
    assert parsed["next"] == "preference"
    assert len(parsed["plan_steps"]) == 1


def test_normalize_next_replan_picks_pending():
    from agent.supervisor.header import normalize_next

    steps = [
        {"id": "1", "goal": "a", "assignee": "preference", "status": "done"},
        {"id": "2", "goal": "b", "assignee": "traffic_weather", "status": "pending"},
    ]
    assert normalize_next("replan", steps) == "traffic_weather"


def test_normalize_next_invalid_falls_back_to_end_when_all_done():
    from agent.supervisor.header import normalize_next

    steps = [
        {"id": "1", "goal": "a", "assignee": "writer", "status": "done"},
    ]
    assert normalize_next("bogus", steps) == "end"


def test_normalize_next_skips_completed_assignee():
    from agent.supervisor.header import normalize_next

    steps = [
        {"id": "1", "goal": "a", "assignee": "preference", "status": "done"},
        {"id": "2", "goal": "b", "assignee": "traffic_weather", "status": "pending"},
    ]
    assert normalize_next("preference", steps, completed={"preference"}) == "traffic_weather"


def test_apply_header_visit_limit():
    from agent.supervisor.header import MAX_HEADER_VISITS, apply_header_visit_limit

    assert apply_header_visit_limit(1) is None
    assert apply_header_visit_limit(MAX_HEADER_VISITS) is None
    assert apply_header_visit_limit(MAX_HEADER_VISITS + 1) == "end"


def test_parse_header_response_ask_user_default_question():
    from agent.supervisor.header import parse_header_response

    raw = json.dumps({"plan_steps": [], "next": "ask_user"})
    parsed = parse_header_response(raw)
    assert parsed["next"] == "ask_user"
    assert parsed["ask_user_question"]


def test_header_plan_forces_end_on_loop_limit(monkeypatch):
    from agent.supervisor.header import header_plan

    monkeypatch.setattr(
        "agent.supervisor.header._invoke_header_model",
        lambda _msgs: '{"plan_steps":[],"next":"preference"}',
    )

    state = {
        "user_query": "test",
        "header_visits": 8,
        "plan_steps": [],
        "agent_trace": [],
    }
    result = header_plan(state)  # type: ignore[arg-type]
    assert result["next"] == "end"
    assert result["header_visits"] == 9


def test_header_plan_does_not_redispatch_completed_preference(monkeypatch):
    from agent.supervisor.header import header_plan

    llm_plan = {
        "plan_steps": [
            {"id": "1", "goal": "解读偏好", "assignee": "preference", "status": "running"},
            {"id": "2", "goal": "查天气", "assignee": "traffic_weather", "status": "pending"},
            {"id": "3", "goal": "成稿", "assignee": "writer", "status": "pending"},
        ],
        "next": "preference",
    }
    monkeypatch.setattr(
        "agent.supervisor.header._invoke_header_model",
        lambda _msgs: json.dumps(llm_plan, ensure_ascii=False),
    )

    state = {
        "user_query": "帮我规划北京三日慢旅行",
        "header_visits": 1,
        "plan_steps": llm_plan["plan_steps"],
        "agent_trace": [
            {"assignee": "header", "summary": "next=preference"},
            {"assignee": "preference", "summary": "prefs=0 items, compress=no"},
        ],
    }
    result = header_plan(state)  # type: ignore[arg-type]
    assert result["next"] == "traffic_weather"
    pref = next(s for s in result["plan_steps"] if s["assignee"] == "preference")
    assert pref["status"] == "done"
    traffic = next(s for s in result["plan_steps"] if s["assignee"] == "traffic_weather")
    assert traffic["status"] == "running"


def test_header_short_path_skips_preference(monkeypatch):
    from agent.supervisor.header import header_plan

    monkeypatch.setattr(
        "agent.supervisor.header._invoke_header_model",
        lambda _msgs: (_ for _ in ()).throw(AssertionError("LLM should not be called")),
    )
    state = {
        "user_query": "北京明天天气怎么样",
        "header_visits": 0,
        "plan_steps": [],
        "agent_trace": [],
    }
    result = header_plan(state)  # type: ignore[arg-type]
    assert result["next"] == "traffic_weather"
    assert all(s["assignee"] != "preference" for s in result["plan_steps"])
    assert all(s["assignee"] != "itinerary" for s in result["plan_steps"])


def test_events_from_header_update():
    from agent.supervisor.graph import _events_from_node_update

    update = {
        "plan_steps": [{"id": "1", "goal": "查天气", "assignee": "traffic_weather", "status": "running"}],
        "next": "traffic_weather",
    }
    events = _events_from_node_update("header", update, prior_state={})
    names = [e["event"] for e in events]
    assert "supervisor_plan" in names
    assert "agent_dispatch" in names
    dispatch = next(e for e in events if e["event"] == "agent_dispatch")
    assert dispatch["data"]["assignee"] == "traffic_weather"
