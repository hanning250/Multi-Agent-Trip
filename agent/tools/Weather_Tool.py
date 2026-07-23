"""和风天气查询工具模块"""
import os
import requests

from langchain_core.tools import tool
from utils.config_handler import agent_conf
from utils.logger_handler import logger

QWEATHER_PLACEHOLDER_API_KEY = "YOUR_QWEATHER_API_KEY"
QWEATHER_PLACEHOLDER_API_HOST = "YOUR_QWEATHER_API_HOST"


def _get_qweather_api_key() -> str | None:
    env_api_key = os.getenv("WEATHER_API_KEY", "").strip()
    if env_api_key:
        return env_api_key

    config_api_key = str(agent_conf.get("weather_api_key", "")).strip()
    if config_api_key and config_api_key != QWEATHER_PLACEHOLDER_API_KEY:
        return config_api_key

    return None


def _get_qweather_api_host() -> str:
    env_host = os.getenv("WEATHER_API_HOST", "").strip()
    if env_host:
        return env_host.rstrip("/")

    config_host = str(agent_conf.get("weather_api_host", "")).strip()
    if config_host and config_host != QWEATHER_PLACEHOLDER_API_HOST:
        return config_host.rstrip("/")

    return ""


def _request_qweather_json(url: str, params: dict[str, str]) -> dict:
    response = requests.get(url, params=params, timeout=10)
    response.raise_for_status()

    data = response.json()
    if data.get("code") != "200":
        raise ValueError(f"QWeather API返回异常，code={data.get('code')}")

    return data


def _get_location_id(city: str, api_key: str, api_host: str) -> str:
    geo_url = f"https://{api_host}/geo/v2/city/lookup"
    geo_data = _request_qweather_json(geo_url, {"location": city, "key": api_key})
    locations = geo_data.get("location") or []
    if not locations:
        raise ValueError(f"未匹配到城市：{city}")

    return locations[0]["id"]


def _format_weather_forecast_item(forecast: dict) -> str:
    text_day = forecast.get("textDay", "未知")
    text_night = forecast.get("textNight", "未知")
    weather_text = text_day if text_day == text_night else f"白天{text_day}，夜间{text_night}"
    precip = forecast.get("precip")
    precip_text = f"预计日降水量{precip}毫米" if precip not in (None, "") else "预计日降水量暂无"

    return (
        f"{forecast.get('fxDate', '未知日期')}："
        f"{weather_text}，"
        f"气温{forecast.get('tempMin', '未知')}至{forecast.get('tempMax', '未知')}摄氏度，"
        f"空气湿度{forecast.get('humidity', '未知')}%，"
        f"{forecast.get('windDirDay', '未知')}风{forecast.get('windScaleDay', '未知')}级，"
        f"{precip_text}"
    )


def _format_weather_forecast_report(city: str, forecasts: list[dict]) -> str:
    forecast_items = [_format_weather_forecast_item(forecast) for forecast in forecasts[:3]]
    return f"城市{city}未来三天天气预报：" + "；".join(forecast_items)


@tool
def get_weather(city: str) -> str:
    """Return the next three days' weather forecast for the given city using QWeather API."""
    normalized_city = city.strip()
    if not normalized_city:
        return "天气查询失败：城市名称不能为空"

    api_key = _get_qweather_api_key()
    if not api_key:
        return "天气查询失败：未配置 weather_api_key"

    api_host = _get_qweather_api_host()
    if not api_host:
        return "天气查询失败：未配置 weather_api_host，请到和风天气控制台获取您的独立API Host"

    try:
        location_id = _get_location_id(normalized_city, api_key, api_host)
        forecast_url = f"https://{api_host}/v7/weather/3d"
        forecast_data = _request_qweather_json(
            forecast_url,
            {"location": location_id, "key": api_key},
        )
        daily_forecasts = forecast_data.get("daily") or []
        if not daily_forecasts:
            return f"天气查询失败：未获取到{normalized_city}的天气预报数据"

        return _format_weather_forecast_report(normalized_city, daily_forecasts)

    except Exception as e:
        logger.error(f"[get_weather]调用天气API失败: {str(e)}")
        return f"天气查询失败：未能获取{normalized_city}的天气预报，原因：{str(e)}"
