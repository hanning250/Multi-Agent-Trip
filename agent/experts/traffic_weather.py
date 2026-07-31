"""Traffic & weather ReAct expert: weather, train traffic, and date tools."""

from __future__ import annotations

import json
import logging
import re
import uuid
from typing import Any

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, BaseMessage, SystemMessage, ToolMessage

from agent.supervisor.state import TripState
from agent.mcp.traffic import load_traffic_mcp_tools_sync
from agent.tools.domain.agent_tools import get_current_date, get_train_traffic, get_weather
from agent.tools.runtime.middleware import wrap_agent_tools
from model.factory import get_chat_model
from utils.prompt_loader import load_prompt

_logger = logging.getLogger(__name__)

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)

_TOOL_LABELS = {
    "get_weather": "天气工具",
    "get_train_traffic": "交通工具",
    "get_current_date": "日期工具",
}

_TOOL_ACTIONS = {
    "get_weather": "查询目的地天气",
    "get_train_traffic": "查询火车/高铁车次",
    "get_current_date": "确认当前日期",
}

_DEFAULT_FACTS: dict[str, Any] = {
    "weather": [],
    "trains": [],
    "as_of_date": "",
    "errors": [],
}


def _tool_label(tool_name: str) -> str:
    return _TOOL_LABELS.get(tool_name, tool_name)


def _tool_action(tool_name: str) -> str:
    return _TOOL_ACTIONS.get(tool_name, "调用辅助能力")


def _safe_result_summary(tool_name: str, content: object) -> str:
    text = str(content).strip().replace("\n", " ")
    if not text:
        return f"{_tool_label(tool_name)}已返回结果"
    if text.startswith("{") or text.startswith("["):
        return f"{_tool_label(tool_name)}已返回结构化结果"
    return text[:90] + ("..." if len(text) > 90 else "")


def extract_json_object(text: str) -> dict[str, Any] | None:
    """Parse a JSON object from raw model output (plain, fenced, or embedded)."""
    raw = (text or "").strip()
    if not raw:
        return None
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    for match in _JSON_FENCE_RE.finditer(raw):
        block = match.group(1).strip()
        try:
            parsed = json.loads(block)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue
    start = raw.find("{")
    end = raw.rfind("}")
    if start >= 0 and end > start:
        try:
            parsed = json.loads(raw[start : end + 1])
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
    return None


def normalize_facts(raw: Any) -> dict[str, Any]:
    """Ensure facts shape: weather[], trains[], as_of_date, errors[]."""
    if not isinstance(raw, dict):
        return dict(_DEFAULT_FACTS)

    weather = raw.get("weather")
    trains = raw.get("trains")
    errors = raw.get("errors")

    return {
        "weather": weather if isinstance(weather, list) else [],
        "trains": trains if isinstance(trains, list) else [],
        "as_of_date": str(raw.get("as_of_date") or ""),
        "errors": errors if isinstance(errors, list) else [],
    }


def get_current_traffic_weather_goal(plan_steps: list[dict[str, Any]] | None) -> str:
    """Return goal text for the active traffic_weather plan step."""
    steps = plan_steps or []
    for step in steps:
        if step.get("assignee") != "traffic_weather":
            continue
        status = step.get("status") or "pending"
        if status in ("pending", "running"):
            goal = (step.get("goal") or "").strip()
            if goal:
                return goal
    for step in steps:
        if step.get("assignee") == "traffic_weather":
            return (step.get("goal") or "").strip()
    return ""


def parse_facts_from_content(content: str) -> dict[str, Any]:
    """Parse model final content into normalized facts dict."""
    parsed = extract_json_object(content)
    if parsed:
        return normalize_facts(parsed)
    return normalize_facts(None)


def _tool_result_text(content: object) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and "text" in item:
                parts.append(str(item.get("text") or ""))
            else:
                parts.append(str(item))
        return "\n".join(p for p in parts if p).strip()
    return str(content).strip()


def hydrate_facts_from_tool_messages(
    facts: dict[str, Any],
    messages: list[BaseMessage],
) -> dict[str, Any]:
    """Backfill weather/train summaries from tool outputs when model JSON is thin."""
    out = normalize_facts(facts)
    tool_names_by_call_id: dict[str, str] = {}

    for message in messages:
        if isinstance(message, AIMessage):
            for tool_call in message.tool_calls or []:
                call_id = str(tool_call.get("id") or "")
                name = str(tool_call.get("name") or "")
                if call_id and name:
                    tool_names_by_call_id[call_id] = name
            continue
        if not isinstance(message, ToolMessage):
            continue
        call_id = str(message.tool_call_id or "")
        tool_name = str(
            getattr(message, "name", None)
            or tool_names_by_call_id.get(call_id)
            or ""
        )
        text = _tool_result_text(message.content)
        if not text:
            continue
        lower_name = tool_name.lower()
        if "weather" in lower_name and not out["weather"]:
            if "失败" in text or "不能为空" in text or "未配置" in text:
                out["errors"].append({"tool": tool_name or "get_weather", "message": text})
            else:
                city = ""
                if text.startswith("城市") and "未来" in text:
                    city = text[2: text.find("未来")].strip()
                out["weather"].append({
                    "city": city,
                    "summary": text,
                })
        elif "train" in lower_name and not out["trains"]:
            if "失败" in text or "缺少" in text or "暂无" in text:
                out["errors"].append({"tool": tool_name or "get_train_traffic", "message": text})
            else:
                out["trains"].append({"summary": text, "items": []})
        elif "date" in lower_name and not out["as_of_date"]:
            # Accept YYYY-MM-DD anywhere in date tool output.
            match = re.search(r"\d{4}-\d{2}-\d{2}", text)
            if match:
                out["as_of_date"] = match.group(0)
    return out


def collect_tool_events(messages: list[BaseMessage]) -> list[dict[str, Any]]:
    """Build tool_status-like event payloads from agent message history."""
    events: list[dict[str, Any]] = []
    started: set[str] = set()
    completed: set[str] = set()
    tool_names_by_call_id: dict[str, str] = {}

    for message in messages:
        if isinstance(message, AIMessage):
            for tool_call in message.tool_calls or []:
                call_id = str(tool_call.get("id") or "")
                tool_name = str(tool_call.get("name") or "")
                if not call_id or not tool_name or call_id in started:
                    continue
                started.add(call_id)
                tool_names_by_call_id[call_id] = tool_name
                events.append({
                    "tool_name": tool_name,
                    "label": _tool_label(tool_name),
                    "action": _tool_action(tool_name),
                    "status": "running",
                })
            continue

        if isinstance(message, ToolMessage):
            call_id = str(message.tool_call_id or "")
            if not call_id or call_id in completed:
                continue
            completed.add(call_id)
            tool_name = str(
                getattr(message, "name", None)
                or tool_names_by_call_id.get(call_id)
                or "tool"
            )
            events.append({
                "tool_name": tool_name,
                "label": _tool_label(tool_name),
                "action": _tool_action(tool_name),
                "status": "done",
                "summary": _safe_result_summary(tool_name, message.content),
            })

    return events


def _final_ai_content(messages: list[BaseMessage]) -> str:
    for message in reversed(messages):
        if isinstance(message, AIMessage) and message.content and not message.tool_calls:
            return str(message.content).strip()
    for message in reversed(messages):
        if isinstance(message, AIMessage) and message.content:
            return str(message.content).strip()
    return ""


_CITY_HINTS = (
    "北京", "上海", "天津", "重庆", "杭州", "南京", "苏州", "无锡", "宁波",
    "成都", "重庆", "武汉", "长沙", "广州", "深圳", "珠海", "厦门", "福州",
    "西安", "郑州", "青岛", "济南", "大连", "沈阳", "哈尔滨", "长春",
    "昆明", "贵阳", "南宁", "海口", "三亚", "拉萨", "乌鲁木齐", "兰州",
    "银川", "西宁", "呼和浩特", "太原", "石家庄", "合肥", "南昌", "香港",
    "澳门", "台北",
)


def extract_city_hint(*texts: str) -> str:
    """Best-effort city extraction from user/goal text for tool prompting."""
    blob = " ".join(t for t in texts if t)
    if not blob:
        return ""
    for city in _CITY_HINTS:
        if city in blob:
            return city
    match = re.search(r"([\u4e00-\u9fff]{2,4})市", blob)
    if match:
        return match.group(1)
    return ""


def _is_weather_only_query(user_query: str, goal: str) -> bool:
    blob = f"{user_query} {goal}"
    train_kw = ("火车", "高铁", "车次", "铁路", "动车", "出发", "到达")
    if any(k in blob for k in train_kw):
        return False
    weather_kw = ("天气", "气温", "下雨", "下雪", "降雨", "温度")
    return any(k in blob for k in weather_kw)


def _build_user_prompt(
    *,
    goal: str,
    user_query: str,
    constraints: dict[str, Any] | None,
    prefs: dict[str, Any] | None,
    compressed_context: str | dict[str, Any] | None,
    city_hint: str = "",
) -> str:
    parts = [
        "## 本步计划目标",
        goal or user_query or "（未指定）",
    ]
    if user_query and goal and user_query.strip() != goal.strip():
        parts.extend(["", "## 用户本轮消息", user_query])
    if city_hint:
        parts.extend([
            "",
            "## 已抽取城市（必须用于 get_weather.city）",
            city_hint,
        ])
    if constraints:
        parts.extend(["", "## constraints", json.dumps(constraints, ensure_ascii=False)])
    if prefs:
        parts.extend(["", "## prefs", json.dumps(prefs, ensure_ascii=False)])
    if compressed_context:
        if isinstance(compressed_context, dict):
            ctx_text = json.dumps(compressed_context, ensure_ascii=False)
        else:
            ctx_text = compressed_context
        parts.extend(["", "## 压缩上下文", ctx_text])
    parts.extend([
        "",
        "## 任务",
        "按需调用工具完成本步目标，最后只输出一个符合规范的 facts JSON 对象。",
        "若上方已给出城市，必须调用 get_weather(city=<该城市>)，禁止在 errors 里写「未指定城市」。",
        "纯天气问题不要调用 get_train_traffic。",
    ])
    return "\n".join(parts)


def _resolve_traffic_tools(*, weather_only: bool = False) -> tuple[list[Any], str]:
    """Prefer weather/train MCP tools; fall back to in-process @tool bindings."""
    mcp_tools = load_traffic_mcp_tools_sync()
    if mcp_tools:
        tools = list(mcp_tools)
        if weather_only:
            tools = [t for t in tools if "train" not in str(getattr(t, "name", "")).lower()]
        tools = tools + [get_current_date]
        return tools, "mcp"
    _logger.warning("[TrafficWeather] MCP unavailable; falling back to in-process tools")
    if weather_only:
        return [get_weather, get_current_date], "direct"
    return [get_weather, get_train_traffic, get_current_date], "direct"


def _direct_weather_fallback(city: str) -> dict[str, Any] | None:
    """Call in-process weather when agent path returned no weather facts."""
    city = (city or "").strip()
    if not city:
        return None
    try:
        from agent.tools.domain.weather import query_weather

        text = query_weather(city)
    except Exception as exc:
        _logger.exception("[TrafficWeather] direct weather fallback failed: %s", exc)
        return {
            "city": city,
            "summary": "",
            "error": str(exc),
        }
    if not text:
        return None
    if "失败" in text or "不能为空" in text or "未配置" in text:
        return {"city": city, "summary": "", "error": text}
    return {"city": city, "summary": text}


def _create_traffic_weather_agent(tools: list[Any]):
    return create_agent(
        model=get_chat_model("traffic_weather"),
        tools=wrap_agent_tools(tools),
        system_prompt=SystemMessage(content=load_prompt("traffic_weather")),
    )


def run_traffic_weather(state: TripState) -> dict[str, Any]:
    """Run traffic/weather ReAct expert; return facts + tool_events for SSE."""
    goal = get_current_traffic_weather_goal(state.get("plan_steps"))
    user_query = state.get("user_query") or ""
    city_hint = extract_city_hint(user_query, goal)
    weather_only = _is_weather_only_query(user_query, goal)
    user_prompt = _build_user_prompt(
        goal=goal,
        user_query=user_query,
        constraints=state.get("constraints"),
        prefs=state.get("prefs"),
        compressed_context=state.get("compressed_context"),
        city_hint=city_hint,
    )
    messages = [
        {"role": "user", "content": user_prompt},
    ]
    trace_id = uuid.uuid4().hex[:12]
    thread_id = state.get("thread_id") or state.get("session_id") or "traffic-weather"
    config = {
        "configurable": {
            "thread_id": thread_id,
            "trace_id": trace_id,
        }
    }

    facts = normalize_facts(None)
    tool_events: list[dict[str, Any]] = []
    invoke_error: str | None = None
    tools_source = "direct"

    try:
        tools, tools_source = _resolve_traffic_tools(weather_only=weather_only)
        agent = _create_traffic_weather_agent(tools)
        result = agent.invoke({"messages": messages}, config=config)
        result_messages = result.get("messages") or []
        tool_events = collect_tool_events(result_messages)
        content = _final_ai_content(result_messages)
        facts = parse_facts_from_content(content)
        facts = hydrate_facts_from_tool_messages(facts, result_messages)
        if not content and not any([facts["weather"], facts["trains"], facts["as_of_date"]]):
            facts["errors"].append({
                "tool": "traffic_weather",
                "message": "模型未返回可解析的 facts JSON",
            })
            _logger.warning("[TrafficWeather] empty or unparseable model output")
        elif not any([facts["weather"], facts["trains"], facts["as_of_date"], facts["errors"]]):
            facts["errors"].append({
                "tool": "traffic_weather",
                "message": "未能解析出有效天气/车次 facts",
            })
            _logger.warning("[TrafficWeather] parsed facts appear empty")
    except Exception as exc:
        invoke_error = str(exc)
        _logger.exception("[TrafficWeather] agent invoke failed: %s", exc)
        facts["errors"].append({
            "tool": "traffic_weather",
            "message": invoke_error,
        })

    if not facts.get("weather") and city_hint:
        fallback = _direct_weather_fallback(city_hint)
        if fallback and fallback.get("summary"):
            facts["weather"] = [{
                "city": fallback["city"],
                "summary": fallback["summary"],
            }]
            # Drop stale "missing city" style errors once we have weather.
            facts["errors"] = [
                err for err in (facts.get("errors") or [])
                if not (
                    isinstance(err, dict)
                    and any(
                        token in str(err.get("message") or "")
                        for token in ("未指定", "缺少", "城市名称不能为空")
                    )
                )
            ]
            tool_events.append({
                "tool_name": "get_weather",
                "label": _tool_label("get_weather"),
                "action": _tool_action("get_weather"),
                "status": "done",
                "summary": _safe_result_summary("get_weather", fallback["summary"]),
            })
            tools_source = f"{tools_source}+direct_fallback"
        elif fallback and fallback.get("error"):
            facts["errors"].append({
                "tool": "get_weather",
                "city": city_hint,
                "message": fallback["error"],
            })

    trace_summary = (
        f"weather={len(facts.get('weather', []))}, "
        f"trains={len(facts.get('trains', []))}, "
        f"tools={len(tool_events)}, "
        f"source={tools_source}"
    )
    if invoke_error:
        trace_summary += ", error=yes"

    return {
        "facts": facts,
        "tool_events": tool_events,
        "agent_trace": [{
            "assignee": "traffic_weather",
            "summary": trace_summary,
        }],
    }
