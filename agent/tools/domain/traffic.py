"""火车票/高铁实时查询工具模块（阿里云市场 API）。"""

from __future__ import annotations

import datetime
import os
from typing import Any

import requests
from agent.tools.runtime.http_retry import request_with_retry
from agent.tools.runtime.tool_health import ToolHealth, register_tool_health
from langchain_core.tools import tool
from utils.logger_handler import logger


ALIYUN_TRAIN_API_URL = "https://jmhccx.market.alicloudapi.com/train-query/ticket"
TRANSPORT_HIGH_SPEED = "高铁"
TRANSPORT_NORMAL_TRAIN = "火车"


def _get_train_appcode() -> str | None:
    """获取阿里云 API 调用凭证 AppCode。"""
    env_appcode = os.getenv("ALIYUN_TRAIN_APPCODE", "").strip()
    if env_appcode:
        return env_appcode
    return None


def _normalize_city(city: str, field_name: str) -> str:
    """规范化城市名称输入。"""
    normalized_city = city.strip()
    if not normalized_city:
        raise ValueError(f"{field_name}不能为空")
    if normalized_city.endswith("市"):
        normalized_city = normalized_city[:-1]
    return normalized_city


def _normalize_departure_date(departure_date: str | None) -> str:
    """规范化出发日期。"""
    if not departure_date or not departure_date.strip():
        return datetime.date.today().strftime("%Y-%m-%d")

    normalized_date = departure_date.strip()
    try:
        datetime.datetime.strptime(normalized_date, "%Y-%m-%d")
    except ValueError as exc:
        raise ValueError("出发日期必须为YYYY-MM-DD格式") from exc

    return normalized_date


def _normalize_transport_type(transport_type: str | None) -> list[tuple[str, str]]:
    """规范化交通工具类型，并转换成接口需要的参数格式。"""
    normalized_type = (transport_type or "").strip()
    if not normalized_type:
        return [(TRANSPORT_NORMAL_TRAIN, "0"), (TRANSPORT_HIGH_SPEED, "1")]

    if normalized_type == TRANSPORT_HIGH_SPEED:
        return [(TRANSPORT_HIGH_SPEED, "1")]

    if normalized_type == TRANSPORT_NORMAL_TRAIN:
        return [(TRANSPORT_NORMAL_TRAIN, "0")]

    raise ValueError("交通工具只支持火车或高铁")


def _request_train_ticket(
    appcode: str,
    start_city: str,
    end_city: str,
    departure_date: str,
    is_high_speed: str,
) -> dict[str, Any]:
    """调用阿里云火车票 API，请求实时车次数据。"""
    headers = {
        "Authorization": f"APPCODE {appcode}",
        "Content-Type": "application/x-www-form-urlencoded; charset=UTF-8",
    }
    payload = {
        "start": start_city,
        "end": end_city,
        "date": departure_date,
        "ishigh": is_high_speed,
    }

    response = request_with_retry(
        lambda: requests.post(
            ALIYUN_TRAIN_API_URL,
            headers=headers,
            data=payload,
            timeout=12,
        ),
        operation_name="阿里云火车票 API",
    )
    try:
        data = response.json()
    except ValueError:
        response.raise_for_status()
        raise ValueError(f"接口返回非JSON内容，HTTP状态码={response.status_code}，内容前200字符：{response.text[:200]}")

    api_code = str(data.get("code", data.get("status", ""))).strip()
    message = str(data.get("msg") or data.get("message") or data.get("reason") or "").strip()
    has_payload = any(data.get(key) for key in ("data", "result", "list", "trains", "trainList"))
    is_success_message = any(keyword in message.lower() for keyword in ("success", "成功"))
    is_no_data = any(keyword in message for keyword in ("查无数据", "无数据")) or api_code == "201"
    is_station_error = any(keyword in message for keyword in ("站名不正确", "车站")) or api_code == "400"

    if is_no_data:
        return data
    if is_station_error:
        station_hint = "请检查城市名称是否正确，不要带'市'字"
        raise ValueError(f"站名错误：{message or station_hint}")
    if api_code and api_code not in {"0", "1", "200", "0000", "success", "SUCCESS"} and not has_payload and not is_success_message:
        raise ValueError(f"接口返回异常，code={api_code}，message={message or '未知错误'}")

    return data


def _pick_first(data: dict[str, Any], keys: tuple[str, ...]) -> Any:
    """从字典中按候选 key 列表依次尝试取值，返回第一个不为 None/空字符串的值。"""
    for key in keys:
        value = data.get(key)
        if value not in (None, ""):
            return value
    return None


def _find_train_items(value: Any) -> list[dict[str, Any]]:
    """从任意嵌套的 JSON 结构中，递归地把车次列表找出来。"""
    if isinstance(value, list):
        dict_items = [item for item in value if isinstance(item, dict)]
        if dict_items and any(_looks_like_train_item(item) for item in dict_items):
            return dict_items

        for item in dict_items:
            found = _find_train_items(item)
            if found:
                return found

    if isinstance(value, dict):
        for key in ("data", "result", "list", "trains", "trainList", "rows", "items"):
            found = _find_train_items(value.get(key))
            if found:
                return found

        nested_lists = [_find_train_items(item) for item in value.values()]
        return next((items for items in nested_lists if items), [])

    return []


def _looks_like_train_item(item: dict[str, Any]) -> bool:
    """启发式判断：一个 dict 看起来像不像一条车次记录。"""
    train_no = _pick_first(item, ("trainno", "trainNo", "train_no", "trainCode", "train_code", "checi", "车次"))
    start_time = _pick_first(item, ("departuretime", "startTime", "start_time", "departTime", "depart_time", "出发时间"))
    return bool(train_no or start_time)


def _format_seat_info(item: dict[str, Any]) -> tuple[str, str]:
    """从车次 dict 中解析座位等级的票价和余票信息。"""
    seat_map = [
        ("ze", "二等座"),
        ("zy", "一等座"),
        ("swz", "商务座"),
        ("yz", "硬座"),
        ("yw", "硬卧"),
        ("rw", "软卧"),
        ("wz", "无座"),
        ("gr", "高软"),
    ]
    price_parts: list[str] = []
    seat_parts: list[str] = []
    for key, label in seat_map:
        seat_info = item.get(key)
        if isinstance(seat_info, dict):
            price = seat_info.get("price")
            num = seat_info.get("num")
            if price and price != "--":
                price_parts.append(f"{label}{price}")
            if num and num not in ("--", "无"):
                seat_parts.append(f"{label}{num}")
    return ("；".join(price_parts), "；".join(seat_parts))


def _format_train_item(item: dict[str, Any]) -> str:
    """把一条车次 dict 格式化成一句中文描述。"""
    train_no = _pick_first(item, ("trainno", "trainNo", "train_no", "trainCode", "train_code", "checi", "车次")) or "未知车次"
    from_station = _pick_first(item, ("departstation", "fromStation", "from_station", "startStation", "start_station", "出发站"))
    to_station = _pick_first(item, ("terminalstation", "toStation", "to_station", "endStation", "end_station", "到达站"))
    start_time = _pick_first(item, ("departuretime", "startTime", "start_time", "departTime", "depart_time", "出发时间")) or "未知出发时间"
    arrive_time = _pick_first(item, ("arrivaltime", "arriveTime", "arrive_time", "arrivalTime", "arrival_time", "到达时间")) or "未知到达时间"
    duration = _pick_first(item, ("costtime", "duration", "lishi", "runTime", "runtime", "历时"))
    price = _pick_first(item, ("price", "minPrice", "lowestPrice", "ticketPrice", "票价"))
    seat = _pick_first(item, ("seat", "seatInfo", "tickets", "ticketInfo", "余票"))

    if not price or not seat:
        price_text_extra, seat_text_extra = _format_seat_info(item)
        if not price:
            price = price_text_extra
        if not seat:
            seat = seat_text_extra

    station_text = f"，{from_station}->{to_station}" if from_station and to_station else ""
    duration_text = f"，历时{duration}" if duration else ""
    price_text = f"，参考票价{price}" if price else ""
    seat_text = f"，余票[{seat}]" if seat else ""

    return f"{train_no}{station_text}：{start_time}出发，{arrive_time}到达{duration_text}{price_text}{seat_text}"


def _format_raw_data(data: dict[str, Any]) -> str:
    """兜底格式化函数：当标准车次解析逻辑失效时调用。"""
    message = data.get("msg") or data.get("message") or data.get("reason")
    result = data.get("data") or data.get("result") or data
    return f"接口已返回数据，但未识别到标准车次列表。提示：{message or '无'}；原始摘要：{str(result)[:800]}"


def _format_train_ticket_report(
    start_city: str,
    end_city: str,
    departure_date: str,
    transport_name: str,
    data: dict[str, Any],
) -> str:
    """把一次 API 调用的原始结果格式化成最终给用户/Agent 看的一段中文报告。"""
    message = str(data.get("msg") or data.get("message") or data.get("reason") or "").strip()
    is_no_data = any(keyword in message for keyword in ("查无数据", "无数据")) or str(data.get("code", "")) == "201"
    train_items = _find_train_items(data)
    if not train_items:
        if is_no_data:
            return f"{departure_date}{start_city}到{end_city}的{transport_name}暂无直达车次数据，建议尝试其他日期或交通方式"
        return f"{departure_date}{start_city}到{end_city}的{transport_name}查询结果：{_format_raw_data(data)}"

    formatted_items = [_format_train_item(item) for item in train_items[:8]]
    omitted_count = max(len(train_items) - len(formatted_items), 0)
    omitted_text = f"；另有{omitted_count}趟未展示" if omitted_count else ""
    return (
        f"{departure_date}{start_city}到{end_city}的{transport_name}共查询到{len(train_items)}趟，"
        f"推荐先看这些：" + "；".join(formatted_items) + omitted_text
    )


def _check_train_traffic_health() -> ToolHealth:
    if not _get_train_appcode():
        return ToolHealth(
            tool="get_train_traffic",
            ok=False,
            message="缺少配置：train_api_appcode 或环境变量 ALIYUN_TRAIN_APPCODE",
        )
    return ToolHealth(tool="get_train_traffic", ok=True, message="交通工具配置正常")


register_tool_health("get_train_traffic", _check_train_traffic_health)


def query_train_traffic(
    start_city: str,
    end_city: str,
    departure_date: str = "",
    transport_type: str = "",
) -> str:
    """查询两个城市之间的实时火车票/高铁车次信息（纯函数，供 @tool / MCP 复用）。"""
    try:
        normalized_start = _normalize_city(start_city, "出发城市")
        normalized_end = _normalize_city(end_city, "目的城市")
        normalized_date = _normalize_departure_date(departure_date)
        transport_queries = _normalize_transport_type(transport_type)
    except ValueError as exc:
        return f"交通查询失败：{str(exc)}"

    appcode = _get_train_appcode()
    if not appcode:
        return "交通查询失败：未配置 train_api_appcode 或环境变量 ALIYUN_TRAIN_APPCODE"

    reports: list[str] = []
    for transport_name, is_high_speed in transport_queries:
        try:
            data = _request_train_ticket(
                appcode,
                normalized_start,
                normalized_end,
                normalized_date,
                is_high_speed,
            )
            reports.append(
                _format_train_ticket_report(
                    normalized_start,
                    normalized_end,
                    normalized_date,
                    transport_name,
                    data,
                )
            )
        except Exception as exc:
            logger.error(f"[get_train_traffic]调用交通API失败: {str(exc)}")
            reports.append(
                f"{normalized_date}{normalized_start}到{normalized_end}的{transport_name}查询失败，原因：{str(exc)}"
            )

    return "\n".join(reports)


@tool
def get_train_traffic(
    start_city: str,
    end_city: str,
    departure_date: str = "",
    transport_type: str = "",
) -> str:
    """查询两个城市之间的实时火车票/高铁车次信息。"""
    return query_train_traffic(
        start_city=start_city,
        end_city=end_city,
        departure_date=departure_date,
        transport_type=transport_type,
    )
