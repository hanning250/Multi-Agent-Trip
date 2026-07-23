"""
火车票/高铁实时查询工具模块（阿里云市场 API）。

本模块封装了阿里云市场上的"火车票查询"API，给 Agent 提供一个简单的工具：
输入"出发城市、到达城市、出发日期、交通工具类型"，就能拿到实时车次信息。

== 为什么本模块的代码比天气模块复杂很多？==
阿里云市场上的第三方 API 通常有以下特点（也是初学者理解本模块的关键）：
1. 返回 JSON 结构没有统一标准，字段名五花八门（train_no / trainNo / 车次 都有可能出现）。
2. 状态码不统一，有的接口用 code、有的用 status，成功码可能是 0 / 1 / 200 / 0000 / success。
3. "查无数据"和"接口报错"有时候用同一个 code，需要结合 msg 字段来判断。
4. 车次列表嵌套层级很深，可能藏在 data -> result -> list 这种几层嵌套里。

因此本模块写了很多"鲁棒性代码"来应对这些不稳定性：
- _normalize_* 系列函数：把用户输入清洗成 API 能接受的标准格式。
- _request_train_ticket：宽松地判断接口返回是否成功（兼容多种状态码写法）。
- _find_train_items：递归地从任何嵌套层级里把车次列表"挖"出来。
- _pick_first + _looks_like_train_item：用多字段候选的方式取值，兼容多种 key 命名。

== 交通工具筛选逻辑 ==
API 参数 ishigh："0"=普通火车，"1"=高铁/动车。
如果用户没有指定类型（transport_type 为空），本模块会查两次：
一次普通火车，一次高铁，把两份结果拼起来返回，体验更友好。
"""

from __future__ import annotations

import datetime
import os
from typing import Any

import requests
from agent.tools.http_retry import request_with_retry
from agent.tools.tool_health import ToolHealth, register_tool_health
from langchain_core.tools import tool
from utils.config_handler import agent_conf
from utils.logger_handler import logger


# 阿里云市场火车票查询接口地址（购买 API 后由服务商提供）
ALIYUN_TRAIN_API_URL = "https://jmhccx.market.alicloudapi.com/train-query/ticket"
# 交通工具类型常量：避免在代码里反复写字符串，拼写错误可以提前被发现
TRANSPORT_HIGH_SPEED = "高铁"
TRANSPORT_NORMAL_TRAIN = "火车"


def _get_train_appcode() -> str | None:
    """
    获取阿里云 API 调用凭证 AppCode。

    阿里云市场的 API 认证方式是：在请求头里加 "Authorization: APPCODE {你的AppCode}"。
    这个 AppCode 需要你在阿里云市场购买该 API 后，在控制台找到。

    读取优先级：
        1. 环境变量 ALIYUN_TRAIN_APPCODE（推荐，防止密钥泄露到代码仓库）。
        2. agent_conf 配置文件中的 train_api_appcode。

    返回:
        str | None: 有效的 AppCode 字符串；未配置时返回 None。
    """
    env_appcode = os.getenv("ALIYUN_TRAIN_APPCODE", "").strip()
    if env_appcode:
        return env_appcode

    config_appcode_value = agent_conf.get("train_api_appcode", "")
    if config_appcode_value is None:
        return None
    return config_appcode_value.strip()


def _normalize_city(city: str, field_name: str) -> str:
    """
    规范化城市名称输入。

    处理内容：
        1. 去掉首尾空格。
        2. 空值直接报错。
        3. 如果用户输入末尾带"市"字（比如"北京市"），自动去掉最后一个字，
           因为火车票 API 要求传入的是"北京"这种不带"市"的名称，否则容易查不到。

    参数:
        city:       原始城市名字符串。
        field_name: 字段中文名（"出发城市"或"目的城市"），用于拼错误提示。

    返回:
        str: 规范化后的城市名。

    异常:
        ValueError: 城市名为空时抛出，异常信息里会带上字段名方便定位。
    """
    normalized_city = city.strip()
    if not normalized_city:
        raise ValueError(f"{field_name}不能为空")
    # 切片 [:-1] 表示去掉最后一个字符。例如 "北京市"[:-1] == "北京"
    if normalized_city.endswith("市"):
        normalized_city = normalized_city[:-1]
    return normalized_city


def _normalize_departure_date(departure_date: str | None) -> str:
    """
    规范化出发日期。

    处理规则：
        - 传入的是 None 或空字符串：默认用"今天"作为出发日期。
          这样用户问"北京到上海的火车"时不用额外带日期参数。
        - 有值：严格校验格式必须是 YYYY-MM-DD（比如 2026-07-24）。
          校验失败直接抛异常，避免把脏数据传给 API 得到奇怪的错误。

    参数:
        departure_date: 用户输入的日期字符串，或 None。

    返回:
        str: 格式合法的日期字符串（YYYY-MM-DD）。

    异常:
        ValueError: 日期格式不正确时抛出。
    """
    # 空日期：用今天的日期填充
    if not departure_date or not departure_date.strip():
        return datetime.date.today().strftime("%Y-%m-%d")

    normalized_date = departure_date.strip()
    try:
        # strptime 是 "string parse time" 的缩写，把字符串按给定格式解析成 datetime 对象
        # 解析失败会抛 ValueError，我们在 except 里把它转成更友好的中文提示
        datetime.datetime.strptime(normalized_date, "%Y-%m-%d")
    except ValueError as exc:
        # from exc 保留异常栈，方便调试时看到根因
        raise ValueError("出发日期必须为YYYY-MM-DD格式") from exc

    return normalized_date


def _normalize_transport_type(transport_type: str | None) -> list[tuple[str, str]]:
    """
    规范化交通工具类型，并转换成接口需要的参数格式。

    返回值格式：list[tuple(中文名, 接口参数值)]
    之所以返回列表，是因为"未指定类型"时需要查两次（火车一次 + 高铁一次）。

    参数:
        transport_type: 用户输入，取值范围：""（不指定）、"火车"、"高铁"。

    返回:
        list[tuple[str, str]]: 每个元素是 (显示用中文名, API 参数 ishigh 的值)。
        例如：
            用户选 "高铁" -> [("高铁", "1")]
            用户选 "火车" -> [("火车", "0")]
            用户不选   -> [("火车", "0"), ("高铁", "1")]

    异常:
        ValueError: 传入了"飞机""汽车"等不支持的类型时抛出。
    """
    normalized_type = (transport_type or "").strip()
    if not normalized_type:
        # 未指定类型：两种都查，结果更全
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
    """
    调用阿里云火车票 API，请求实时车次数据。

    这个函数的复杂度主要在于"宽松地判断成功/失败"：
    不同云市场的返回格式千差万别，我们不能写死只认一种状态码，
    而是综合判断 code、message、是否有车次数据等多个条件。

    参数:
        appcode:        阿里云 AppCode，用于身份认证。
        start_city:     出发城市（已规范化，不带"市"字）。
        end_city:       到达城市（已规范化，不带"市"字）。
        departure_date: 出发日期（YYYY-MM-DD）。
        is_high_speed:  "0"=普通火车，"1"=高铁。

    返回:
        dict[str, Any]: 接口返回的原始 JSON（dict 形式）。

    异常:
        ValueError: 当明确判定请求失败（非"查无数据"）时抛出，携带中文错误描述。
        requests.HTTPError: HTTP 协议层面错误（如 401 未授权、500 服务器崩溃）。
    """
    # 阿里云市场 API 要求的请求头：Authorization 格式必须是 "APPCODE XXXXX"
    headers = {
        "Authorization": f"APPCODE {appcode}",
        "Content-Type": "application/x-www-form-urlencoded; charset=UTF-8",
    }
    # 请求体 payload：就是 4 个核心业务参数
    payload = {
        "start": start_city,
        "end": end_city,
        "date": departure_date,
        "ishigh": is_high_speed,
    }

    # POST 请求，data=payload 会把 dict 按 form-urlencoded 格式编码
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
        # 先尝试按 JSON 解析
        data = response.json()
    except ValueError:
        # 如果不是合法 JSON（比如网关直接返回了 HTML 错误页）
        # 先调用 raise_for_status() 看看是不是 HTTP 层面错了
        response.raise_for_status()
        # 否则抛一个自定义异常，附带原始响应前 200 字符，方便排查
        raise ValueError(f"接口返回非JSON内容，HTTP状态码={response.status_code}，内容前200字符：{response.text[:200]}")

    # 尝试读取 code：不同服务商可能用 code 或 status 字段
    api_code = str(data.get("code", data.get("status", ""))).strip()
    # 尝试读取 message：msg / message / reason 都是常见的命名
    message = str(data.get("msg") or data.get("message") or data.get("reason") or "").strip()
    # 是否存在"车次数据"：兼容 data、result、list、trains、trainList 多种常见 key
    has_payload = any(data.get(key) for key in ("data", "result", "list", "trains", "trainList"))
    # message 里是否包含"成功"关键词（有时候 code 不规范，但 message 写了"成功"）
    is_success_message = any(keyword in message.lower() for keyword in ("success", "成功"))
    # "查无数据"：这不是错误，只是当天没车次，需要正常返回给上层
    is_no_data = any(keyword in message for keyword in ("查无数据", "无数据")) or api_code == "201"
    # "站名错误"：用户输入的城市名有问题，单独处理成清晰提示
    is_station_error = any(keyword in message for keyword in ("站名不正确", "车站")) or api_code == "400"

    if is_no_data:
        # 查无数据不算异常，直接把原始数据返回（上层会根据 message 决定怎么展示）
        return data
    if is_station_error:
        raise ValueError(f"站名错误：{message or '请检查城市名称是否正确，不要带\"市\"字'}")
    # 其他情况：code 不在常见成功码集合里 + 没有数据 + message 也没说成功 => 判定为失败
    if api_code and api_code not in {"0", "1", "200", "0000", "success", "SUCCESS"} and not has_payload and not is_success_message:
        raise ValueError(f"接口返回异常，code={api_code}，message={message or '未知错误'}")

    return data


def _pick_first(data: dict[str, Any], keys: tuple[str, ...]) -> Any:
    """
    从字典中按候选 key 列表依次尝试取值，返回第一个不为 None/空字符串的值。

    为什么需要这个函数？
        火车票 API 返回 JSON 里同一个含义的字段名可能有很多种写法，
        比如"车次号"可能叫 trainno / trainNo / train_no / trainCode / train_code / checi / 车次。
        我们不想每处都写长长的 if-elif 链，所以用这个函数来"按优先级尝试"。

    参数:
        data: 要取值的字典。
        keys: 候选 key 元组，按优先级排序（排在前面的先尝试）。

    返回:
        Any: 第一个命中的有效值；全部没命中返回 None。
    """
    for key in keys:
        value = data.get(key)
        # 过滤掉 None 和空字符串：这些都是"没取到值"的标志
        if value not in (None, ""):
            return value
    return None


def _find_train_items(value: Any) -> list[dict[str, Any]]:
    """
    从任意嵌套的 JSON 结构中，递归地把"车次列表"找出来。

    阿里云市场第三方 API 的返回结构很不稳定，车次列表可能藏在：
      data.list 里、或 result.rows 里、或 trainList 里、或更深的嵌套里。
    所以这个函数用"深度优先搜索"的策略，不管包多少层都能把它挖出来。

    判定"找到了"的依据：列表里至少有一个元素是 dict，且看起来像车次数据（用 _looks_like_train_item 判断）。

    参数:
        value: 待搜索的对象，可以是 dict、list、或其他基础类型。

    返回:
        list[dict[str, Any]]: 找到的车次 dict 列表；找不到返回空列表 []。
    """
    # 情况 1：当前 value 本身就是 list
    if isinstance(value, list):
        # 先从 list 里挑出所有 dict 元素
        dict_items = [item for item in value if isinstance(item, dict)]
        # 这些 dict 里至少有一个看起来像"车次项"，就认为找到目标列表了
        if dict_items and any(_looks_like_train_item(item) for item in dict_items):
            return dict_items

        # 否则继续往 list 里的每个 dict 下钻递归
        for item in dict_items:
            found = _find_train_items(item)
            if found:
                return found

    # 情况 2：当前 value 是 dict
    if isinstance(value, dict):
        # 先在"常见的列表 key"里找，命中了就直接下钻
        for key in ("data", "result", "list", "trains", "trainList", "rows", "items"):
            found = _find_train_items(value.get(key))
            if found:
                return found

        # 常见 key 都没命中，就把 dict 的所有 value 都递归搜一遍（最兜底的策略）
        nested_lists = [_find_train_items(item) for item in value.values()]
        # next(iterator, 默认值) 从生成器中取第一个非空结果
        return next((items for items in nested_lists if items), [])

    # 其他类型（str、int、None 等）：不可能包含车次列表，直接返回空
    return []


def _looks_like_train_item(item: dict[str, Any]) -> bool:
    """
    启发式判断：一个 dict 看起来"像不像一条车次记录"？

    判断依据很简单：如果里面有"车次号"字段，或者有"出发时间"字段，
    那就高度可疑是一条车次数据（普通业务数据很少同时带这两个字段）。

    这叫"启发式"，意思是它不是 100% 精确，但在实际场景中够用、而且实现简单。

    参数:
        item: 待判断的字典。

    返回:
        bool: 像车次项返回 True，否则 False。
    """
    train_no = _pick_first(item, ("trainno", "trainNo", "train_no", "trainCode", "train_code", "checi", "车次"))
    start_time = _pick_first(item, ("departuretime", "startTime", "start_time", "departTime", "depart_time", "出发时间"))
    # 两个条件满足任意一个就算命中
    return bool(train_no or start_time)


def _format_seat_info(item: dict[str, Any]) -> tuple[str, str]:
    """
    从车次 dict 中解析座位等级的票价和余票信息。

    阿里云火车票 API 对座位信息的返回格式：
        每个座位是一个 key（如 "ze"=二等座），对应 value 可能是 dict {"price": "553", "num": "有"}。

    本函数处理所有常见座位等级，拼接成"票价信息"和"余票信息"两个字符串。

    参数:
        item: 单条车次的 dict。

    返回:
        tuple[str, str]: (票价描述字符串, 余票描述字符串)，两项用分号分隔，没数据的部分会自动忽略。
    """
    # 座位类型映射：(API key, 中文名称)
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
            # 票价为 "--" 表示暂无数据，不展示
            if price and price != "--":
                price_parts.append(f"{label}{price}")
            # 余票为 "--" 或 "无" 也跳过，避免误导
            if num and num not in ("--", "无"):
                seat_parts.append(f"{label}{num}")
    # 把列表用 "；" 拼成字符串返回
    return ("；".join(price_parts), "；".join(seat_parts))


def _format_train_item(item: dict[str, Any]) -> str:
    """
    把一条车次 dict 格式化成一句中文描述。

    取值策略：大量使用 _pick_first，兼容各种不同的字段命名方式。
    如果票价和余票在顶层没取到，会回退到调用 _format_seat_info 去座位字段里解析。

    参数:
        item: 单条车次 dict。

    返回:
        str: 例如 "G1次，北京南->上海虹桥：07:00出发，11:38到达，历时4小时38分，参考票价二等座553，余票[二等座有]"
    """
    train_no = _pick_first(item, ("trainno", "trainNo", "train_no", "trainCode", "train_code", "checi", "车次")) or "未知车次"
    from_station = _pick_first(item, ("departstation", "fromStation", "from_station", "startStation", "start_station", "出发站"))
    to_station = _pick_first(item, ("terminalstation", "toStation", "to_station", "endStation", "end_station", "到达站"))
    start_time = _pick_first(item, ("departuretime", "startTime", "start_time", "departTime", "depart_time", "出发时间")) or "未知出发时间"
    arrive_time = _pick_first(item, ("arrivaltime", "arriveTime", "arrive_time", "arrivalTime", "arrival_time", "到达时间")) or "未知到达时间"
    duration = _pick_first(item, ("costtime", "duration", "lishi", "runTime", "runtime", "历时"))
    price = _pick_first(item, ("price", "minPrice", "lowestPrice", "ticketPrice", "票价"))
    seat = _pick_first(item, ("seat", "seatInfo", "tickets", "ticketInfo", "余票"))

    # 回退策略：顶层没取到 price 或 seat，就从座位子字段里解析
    if not price or not seat:
        price_text_extra, seat_text_extra = _format_seat_info(item)
        if not price:
            price = price_text_extra
        if not seat:
            seat = seat_text_extra

    # 下面 4 行用"有值才拼接"的方式，避免输出一堆空占位符
    station_text = f"，{from_station}->{to_station}" if from_station and to_station else ""
    duration_text = f"，历时{duration}" if duration else ""
    price_text = f"，参考票价{price}" if price else ""
    seat_text = f"，余票[{seat}]" if seat else ""

    return f"{train_no}{station_text}：{start_time}出发，{arrive_time}到达{duration_text}{price_text}{seat_text}"


def _format_raw_data(data: dict[str, Any]) -> str:
    """
    兜底格式化函数：当标准车次解析逻辑失效时调用。

    典型场景：API 返回了合法 JSON，但里面的数据结构跟我们预料的完全不一样，
    _find_train_items 挖不到任何车次项。这种情况下至少要把原始摘要返回给用户，
    让用户知道"接口不是没反应，只是我解析不出来"，方便后续调试。

    参数:
        data: 接口返回的原始 JSON dict。

    返回:
        str: 包含 message 和前 800 字符原始摘要的提示文字。
    """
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
    """
    把一次 API 调用的原始结果格式化成最终给用户/Agent 看的一段中文报告。

    处理两种情况：
        1. 解析到了车次项：最多展示前 8 趟（避免太长刷屏），后面的提示"另有 N 趟未展示"。
        2. 没解析到车次项：
           - 如果 message 明确说"查无数据"，提示用户换日期或交通方式。
           - 否则调用 _format_raw_data 展示兜底摘要。

    参数:
        start_city:      出发城市。
        end_city:        到达城市。
        departure_date:  出发日期（YYYY-MM-DD）。
        transport_name:  交通工具中文名（"火车"或"高铁"）。
        data:            API 返回的原始 JSON dict。

    返回:
        str: 格式化后的报告字符串。
    """
    message = str(data.get("msg") or data.get("message") or data.get("reason") or "").strip()
    # 是否"查无数据"：这是正常现象，不是错误
    is_no_data = any(keyword in message for keyword in ("查无数据", "无数据")) or str(data.get("code", "")) == "201"
    # 尝试从 JSON 里挖出车次列表
    train_items = _find_train_items(data)
    if not train_items:
        if is_no_data:
            return f"{departure_date}{start_city}到{end_city}的{transport_name}暂无直达车次数据，建议尝试其他日期或交通方式"
        return f"{departure_date}{start_city}到{end_city}的{transport_name}查询结果：{_format_raw_data(data)}"

    # 列表推导式：对前 8 条进行格式化（前 8 趟给用户/Agent 参考就够了）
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


@tool
def get_train_traffic(
    start_city: str,
    end_city: str,
    departure_date: str = "",
    transport_type: str = "",
) -> str:
    """
    【Agent 可调用工具】查询两个城市之间的实时火车票/高铁车次信息。

    这是本模块对外暴露的唯一工具函数。用户只需传入 4 个简单参数，
    本函数会自动完成：输入校验 -> AppCode 读取 -> 按类型分别调用 API -> 解析 JSON -> 拼接报告。

    参数:
        start_city:     出发城市中文名，例如 "北京"、"北京市"（自动去掉"市"字）。必填。
        end_city:       到达城市中文名，例如 "上海"。必填。
        departure_date: 出发日期，格式必须是 "YYYY-MM-DD"，例如 "2026-07-24"。
                        留空或空字符串时默认用"今天"。可选。
        transport_type: 交通工具类型，取值 "" / "火车" / "高铁"。
                        留空表示两种都查，结果会拼接起来。可选。

    返回:
        str: 格式化后的查询报告。出错时会返回明确的中文错误提示（不会抛异常到 Agent 外层）。
    """
    try:
        # 先把所有输入规范化：任一校验失败都会抛 ValueError，在 except 里转成友好文字
        normalized_start = _normalize_city(start_city, "出发城市")
        normalized_end = _normalize_city(end_city, "目的城市")
        normalized_date = _normalize_departure_date(departure_date)
        transport_queries = _normalize_transport_type(transport_type)
    except ValueError as exc:
        return f"交通查询失败：{str(exc)}"

    # 读取阿里云 AppCode
    appcode = _get_train_appcode()
    if not appcode:
        return "交通查询失败：未配置 train_api_appcode 或环境变量 ALIYUN_TRAIN_APPCODE"

    # 逐个查询（可能是 1 次或 2 次，取决于 transport_type 是否为空）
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
            # 单个类型查询失败，记日志后继续处理下一个，不要让整个工具失败
            logger.error(f"[get_train_traffic]调用交通API失败: {str(exc)}")
            reports.append(
                f"{normalized_date}{normalized_start}到{normalized_end}的{transport_name}查询失败，原因：{str(exc)}"
            )

    # 多种交通工具时用换行分隔，阅读更清晰
    return "\n".join(reports)
