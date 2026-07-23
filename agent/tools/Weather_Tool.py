"""
和风天气（QWeather）API 查询工具模块。

本模块封装了和风天气开放平台的调用流程，目标是给 Agent 提供一个"输入城市名，
返回未来三天天气预报"的简单工具函数 get_weather。

整体调用流程（初学者务必理解这个两阶段流程）：
    步骤 1：根据"城市中文名"（如"北京"）去和风天气的"城市地理编码接口"查询，
            获取该城市在和风天气系统里的唯一 ID（location_id，如"101010100"）。
            为什么要这一步？因为天气查询接口不接受城市名，只认 location_id。
    步骤 2：用 location_id 去"3 天天气预报接口"查询，拿到未来三天的天气数据，
            再格式化成人类易读的中文句子返回给 Agent。

API 密钥与 Host 的获取方式：
    - 开发者需要先到 https://dev.qweather.com/ 注册账号，创建项目，获取 API Key。
    - 免费用户和付费用户使用的 API Host 不同，需要到控制台查看自己的 Host。
    - 本模块支持两种配置方式（优先级从高到低）：
        (1) 环境变量：WEATHER_API_KEY、WEATHER_API_HOST
        (2) 配置文件：agent_conf 中的 weather_api_key、weather_api_host
"""

import os
import requests

from agent.tools.http_retry import request_with_retry
from agent.tools.tool_health import ToolHealth, register_tool_health
from langchain_core.tools import tool
from utils.config_handler import agent_conf
from utils.logger_handler import logger


# 占位符常量：用来和配置文件里读取到的值进行比较，
# 如果用户还没改配置，值仍然等于这个占位符，就视为"未配置"。
QWEATHER_PLACEHOLDER_API_KEY = "YOUR_QWEATHER_API_KEY"
QWEATHER_PLACEHOLDER_API_HOST = "YOUR_QWEATHER_API_HOST"


def _get_qweather_api_key() -> str | None:
    """
    获取和风天气 API Key。

    函数名前面的下划线 `_` 是 Python 约定俗成的"内部函数"标记，表示：
    这个函数只在本模块内部使用，其他模块不要直接 import 它。

    读取优先级：
        1. 先读环境变量 WEATHER_API_KEY（推荐用于生产环境，避免密钥写进代码仓库）。
        2. 如果环境变量没有，再读 agent_conf 配置文件中的 weather_api_key。
        3. 如果读到的值还是占位符字符串，视为未配置，返回 None。

    返回:
        str | None: 有效的 API Key 字符串；如果未配置或配置无效，返回 None。
    """
    # 从系统环境变量读取，strip() 去掉首尾多余的空格和换行
    env_api_key = os.getenv("WEATHER_API_KEY", "").strip()
    if env_api_key:
        return env_api_key

    # 环境变量没有，从项目配置文件读取
    config_api_key = str(agent_conf.get("weather_api_key", "")).strip()
    # 这里额外检查"是否还是占位符字符串"，防止用户复制了示例配置但忘记填真实值
    if config_api_key and config_api_key != QWEATHER_PLACEHOLDER_API_KEY:
        return config_api_key

    # 两种方式都没拿到有效 key，返回 None
    return None


def _get_qweather_api_host() -> str:
    """
    获取和风天气 API Host 域名。

    为什么需要单独配置 Host？
        和风天气的"免费开发版"和"付费标准版"使用不同的 API 域名：
        - 免费版：devapi.qweather.com
        - 付费版：api.qweather.com
        用户需要从控制台查到自己对应的 Host 填进来。

    读取优先级同 _get_qweather_api_key：先环境变量，后配置文件。

    返回:
        str: 去掉末尾斜杠后的 Host 字符串（如 "devapi.qweather.com"）。
             未配置时返回空字符串 ""。
    """
    env_host = os.getenv("WEATHER_API_HOST", "").strip()
    if env_host:
        # rstrip("/") 去掉末尾多余的斜杠，避免后面拼接 URL 时出现 "//" 的情况
        return env_host.rstrip("/")

    config_host = str(agent_conf.get("weather_api_host", "")).strip()
    if config_host and config_host != QWEATHER_PLACEHOLDER_API_HOST:
        return config_host.rstrip("/")

    return ""


def _request_qweather_json(url: str, params: dict[str, str]) -> dict:
    """
    通用的和风天气 HTTP GET 请求封装函数。

    为什么要单独封装这个函数？
        城市查询接口和天气查询接口的请求逻辑几乎一样：
        都是 GET 请求、都需要传参数、都要判断返回码是否为 "200"。
        把公共逻辑抽出来，避免重复写相同代码。

    参数:
        url:    完整的请求 URL，例如 "https://devapi.qweather.com/geo/v2/city/lookup"。
        params: URL 查询参数字典，会自动被 requests 拼到 URL 后面。
                例如 {"location": "北京", "key": "xxxx"} 会变成 ?location=北京&key=xxxx。

    返回:
        dict: 接口返回的 JSON 解析后的字典对象。

    异常:
        - requests.HTTPError: HTTP 层面出错（如 404、500、网络断开）。
        - ValueError:      业务层面出错（和风返回的 code 不是 "200"，例如 key 无效、城市不存在）。
    """
    # 发送 GET 请求，timeout=10 表示最多等 10 秒，超时就抛异常，避免程序卡住
    response = request_with_retry(
        lambda: requests.get(url, params=params, timeout=10),
        operation_name="QWeather API",
    )
    # raise_for_status() 会检查 HTTP 状态码：如果是 4xx/5xx，主动抛出 HTTPError 异常
    response.raise_for_status()

    # 解析 JSON 响应体到 dict
    data = response.json()
    # 和风天气的业务成功码是字符串 "200"（注意是字符串，不是数字 200）
    # 这是和风 API 自己的约定，不是 HTTP 状态码
    if data.get("code") != "200":
        raise ValueError(f"QWeather API返回异常，code={data.get('code')}")

    return data


def _get_location_id(city: str, api_key: str, api_host: str) -> str:
    """
    根据城市中文名，查询该城市在和风天气系统中的 location_id。

    和风天气的天气查询接口不接受"北京"这种中文名作为参数，
    只接受"101010100"这种 location_id，所以需要先调用本函数做一次"翻译"。

    参数:
        city:     城市中文名，例如 "北京"、"上海"、"杭州"。
        api_key:  和风天气 API Key。
        api_host: 和风天气 API Host。

    返回:
        str: 城市的 location_id，例如 "101010100"。

    异常:
        ValueError: 当没有匹配到任何城市时抛出（例如用户输入了"火星市"这种不存在的地名）。
    """
    # 城市地理编码接口 URL，拼接方式：https://{host}/geo/v2/city/lookup
    geo_url = f"https://{api_host}/geo/v2/city/lookup"
    # 调用通用请求函数，传 location=城市名 和 key=API Key
    geo_data = _request_qweather_json(geo_url, {"location": city, "key": api_key})

    # 取返回的 location 列表（一个城市名可能匹配多个重名地点，比如"朝阳区"可能指北京或长春）
    locations = geo_data.get("location") or []
    if not locations:
        raise ValueError(f"未匹配到城市：{city}")

    # 简单起见，取匹配结果的第一个城市的 id
    # 如果要更严谨，可以加一个"按人口排序"或"让用户选择"的逻辑
    return locations[0]["id"]


def _format_weather_forecast_item(forecast: dict) -> str:
    """
    把单天的天气预报 JSON 数据格式化成一句中文描述。

    和风天气返回的单天数据长这样（节选）：
        {
            "fxDate": "2026-07-24",
            "textDay": "晴",
            "textNight": "多云",
            "tempMin": "25",
            "tempMax": "35",
            "humidity": "60",
            "windDirDay": "东南",
            "windScaleDay": "3",
            "precip": "0.0"
        }

    本函数把它转成人类可读的一句话，方便 Agent 或用户阅读。

    参数:
        forecast: 单天天气预报的字典对象。

    返回:
        str: 格式化后的中文句子，例如
             "2026-07-24：白天晴，夜间多云，气温25至35摄氏度，空气湿度60%，东南风3级，预计日降水量0.0毫米"
    """
    text_day = forecast.get("textDay", "未知")
    text_night = forecast.get("textNight", "未知")
    # 如果白天和夜间天气相同，就不用重复写两遍，否则写成"白天X，夜间Y"
    weather_text = text_day if text_day == text_night else f"白天{text_day}，夜间{text_night}"

    precip = forecast.get("precip")
    # 降水量字段可能为空字符串或 None，处理一下避免显示成奇怪的内容
    precip_text = f"预计日降水量{precip}毫米" if precip not in (None, "") else "预计日降水量暂无"

    # 用 f-string 把各字段拼接成一句完整的话
    return (
        f"{forecast.get('fxDate', '未知日期')}："
        f"{weather_text}，"
        f"气温{forecast.get('tempMin', '未知')}至{forecast.get('tempMax', '未知')}摄氏度，"
        f"空气湿度{forecast.get('humidity', '未知')}%，"
        f"{forecast.get('windDirDay', '未知')}风{forecast.get('windScaleDay', '未知')}级，"
        f"{precip_text}"
    )


def _format_weather_forecast_report(city: str, forecasts: list[dict]) -> str:
    """
    把多天的天气预报列表，拼接成最终的完整报告。

    参数:
        city:      城市名（用于在报告开头显示）。
        forecasts: 多天预报字典组成的列表，一般是 3 天或 7 天。

    返回:
        str: 最终完整的天气预报字符串，例如
             "城市北京未来三天天气预报：2026-07-24：晴，气温...；2026-07-25：多云...；..."
    """
    # 列表推导式：对 forecasts 的前 3 条（[:3]取切片）逐天调用 _format_weather_forecast_item
    # 切片 [:3] 保证即使接口返回了 7 天，我们也只取前 3 天，符合"未来三天"的工具定义
    forecast_items = [_format_weather_forecast_item(forecast) for forecast in forecasts[:3]]
    # 用 "；" 把每天的句子连起来
    return f"城市{city}未来三天天气预报：" + "；".join(forecast_items)


def _check_weather_health() -> ToolHealth:
    missing_config = []
    if not _get_qweather_api_key():
        missing_config.append("weather_api_key")
    if not _get_qweather_api_host():
        missing_config.append("weather_api_host")

    if missing_config:
        return ToolHealth(
            tool="get_weather",
            ok=False,
            message="缺少配置：" + ", ".join(missing_config),
        )
    return ToolHealth(tool="get_weather", ok=True, message="天气工具配置正常")


register_tool_health("get_weather", _check_weather_health)


@tool
def get_weather(city: str) -> str:
    """
    【Agent 可调用工具】查询指定城市未来三天的天气预报。

    这是本模块对外暴露的唯一工具函数，被 @tool 装饰器包装后，
    可以直接加入 Agent 的 tools 列表中使用。

    内部执行流程：
        1. 校验城市名不能为空。
        2. 读取 API Key 和 Host，没配置就直接返回错误提示（让用户能明白要去配置什么）。
        3. 调用城市查询接口拿到 location_id。
        4. 用 location_id 调用三天天气预报接口。
        5. 把结果格式化成中文句子返回。
        6. 任何异常都被捕获并打日志，返回友好的错误文字（不让 Agent 因为一个工具崩了整个对话）。

    参数:
        city: 要查询天气的城市中文名，例如 "北京"、"上海"。

    返回:
        str: 成功时返回格式化后的天气预报；失败时返回清晰的错误原因描述（中文）。
    """
    # strip() 去掉用户输入首尾多余的空格，例如 "  北京  " 变成 "北京"
    normalized_city = city.strip()
    # 校验：城市名为空就直接返回，没必要继续调用 API 浪费一次请求
    if not normalized_city:
        return "天气查询失败：城市名称不能为空"

    # 读取 API Key，没读到就提示用户去配置
    api_key = _get_qweather_api_key()
    if not api_key:
        return "天气查询失败：未配置 weather_api_key"

    # 读取 API Host，没读到同样提示配置
    api_host = _get_qweather_api_host()
    if not api_host:
        return "天气查询失败：未配置 weather_api_host，请到和风天气控制台获取您的独立API Host"

    try:
        # 步骤 1：根据城市名查 location_id
        location_id = _get_location_id(normalized_city, api_key, api_host)
        # 步骤 2：用 location_id 查未来三天天气预报
        # /v7/weather/3d 中的 "3d" 表示取未来三天
        forecast_url = f"https://{api_host}/v7/weather/3d"
        forecast_data = _request_qweather_json(
            forecast_url,
            {"location": location_id, "key": api_key},
        )
        # 从返回的 JSON 中取 daily 字段（数组形式，存着每天的预报）
        daily_forecasts = forecast_data.get("daily") or []
        if not daily_forecasts:
            return f"天气查询失败：未获取到{normalized_city}的天气预报数据"

        # 格式化成中文报告并返回
        return _format_weather_forecast_report(normalized_city, daily_forecasts)

    except Exception as e:
        # 捕获所有异常，写入日志（方便开发者排查）
        # 然后返回给用户一句友好的错误提示，而不是抛一串看不懂的堆栈
        logger.error(f"[get_weather]调用天气API失败: {str(e)}")
        return f"天气查询失败：未能获取{normalized_city}的天气预报，原因：{str(e)}"
