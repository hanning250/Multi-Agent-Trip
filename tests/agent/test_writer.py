"""Unit tests for writer expert explain helpers (no live LLM)."""

import json


def test_build_memories_used_maps_pref_items_with_id():
    from agent.experts.writer import build_memories_used

    prefs = {
        "items": [
            {
                "id": "mem-1",
                "type": "preference",
                "key": "style",
                "value": "亲子",
                "confidence": 0.9,
            },
            {"key": "days", "value": "3"},
        ],
        "notes": "",
    }
    memories = build_memories_used(prefs)
    assert len(memories) == 1
    assert memories[0]["id"] == "mem-1"
    assert memories[0]["type_label"] == "偏好"
    assert "亲子" in memories[0]["content"]


def test_build_capabilities_from_facts_and_itinerary():
    from agent.experts.writer import build_capabilities

    facts = {
        "weather": [{"city": "杭州", "summary": "晴"}],
        "trains": [],
        "as_of_date": "2026-08-01",
        "errors": [],
    }
    itinerary = {"days": [{"day": 1, "stops": [{"name": "西湖"}]}], "evidence": [], "source": "amap_mcp"}
    caps = build_capabilities(facts, itinerary, [])
    ids = {item["id"] for item in caps}
    assert ids == {"weather", "itinerary"}


def test_build_timeline_merges_plan_steps_and_agent_trace():
    from agent.experts.writer import build_timeline

    plan_steps = [
        {"id": "1", "assignee": "preference", "goal": "解读偏好", "status": "done"},
        {"id": "2", "assignee": "traffic_weather", "goal": "查天气", "status": "done"},
    ]
    agent_trace = [
        {"assignee": "preference", "summary": "prefs=2 items"},
        {"assignee": "traffic_weather", "summary": "weather=1, trains=0"},
    ]
    timeline = build_timeline(plan_steps, agent_trace)
    assert len(timeline) >= 2
    assert timeline[0]["title"] == "偏好解读"
    assert "prefs=2 items" in timeline[0]["detail"]
    assert timeline[1]["title"] == "交通天气"


def test_build_evidence_includes_weather_trains_and_heuristic_note():
    from agent.experts.writer import build_evidence

    facts = {
        "weather": [{"city": "北京", "summary": "多云", "dates": "2026-08-01"}],
        "trains": [{"from": "上海", "to": "杭州", "date": "2026-08-01", "items": [{}]}],
        "as_of_date": "2026-08-01",
        "errors": [],
    }
    itinerary = {"days": [], "evidence": [], "source": "heuristic", "note": "MCP 不可用"}
    evidence = build_evidence(facts, itinerary, [])
    labels = {item["label"] for item in evidence}
    assert "天气" in labels
    assert "车次" in labels
    assert "行程来源" in labels


def test_build_explain_full_shape():
    from agent.experts.writer import build_explain

    state = {
        "user_query": "杭州三日游",
        "prefs": {"items": [{"id": "m1", "type": "preference", "content": "喜欢亲子"}], "notes": ""},
        "facts": {"weather": [{"city": "杭州", "summary": "晴"}], "trains": [], "as_of_date": "", "errors": []},
        "itinerary": {"days": [{"day": 1, "stops": [{"name": "西湖"}]}], "evidence": [], "source": "amap_mcp"},
        "plan_steps": [{"id": "s1", "assignee": "itinerary", "goal": "规划行程", "status": "done"}],
        "agent_trace": [{"assignee": "itinerary", "summary": "days=1"}],
    }
    explain = build_explain(state)
    assert set(explain.keys()) == {"capabilities", "evidence", "timeline", "memories_used"}
    assert explain["memories_used"][0]["id"] == "m1"
    assert any(cap["id"] == "weather" for cap in explain["capabilities"])


def test_parse_final_answer_from_json():
    from agent.experts.writer import _parse_final_answer

    payload = {"final_answer": "杭州三日游建议如下……"}
    text = _parse_final_answer(json.dumps(payload, ensure_ascii=False))
    assert text == "杭州三日游建议如下……"


def test_parse_final_answer_plain_text():
    from agent.experts.writer import _parse_final_answer

    assert _parse_final_answer("纯中文正文") == "纯中文正文"


def test_fallback_prefers_weather_and_hides_mojibake_query():
    from agent.experts.writer import _fallback_final_answer

    state = {
        "user_query": "?????????",
        "facts": {
            "weather": [{"city": "北京", "summary": "明天多云 25~34℃", "dates": "2026-08-01"}],
            "trains": [],
            "as_of_date": "2026-07-31",
            "errors": [],
        },
        "itinerary": {},
    }
    text = _fallback_final_answer(state)  # type: ignore[arg-type]
    assert "?????????" not in text
    assert "北京" in text or "多云" in text
    assert "暂时失败" not in text

