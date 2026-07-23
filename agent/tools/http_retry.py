"""
HTTP 请求重试工具。

只处理网络边界上的短暂失败，不判断具体业务接口的返回语义。
业务层的 code/message/data 仍由各工具模块自己负责解析。
"""

from __future__ import annotations

import time
from collections.abc import Callable

import requests

from utils.logger_handler import logger


RETRYABLE_HTTP_STATUS_CODES = {429, 500, 502, 503, 504}
CIRCUIT_FAILURE_THRESHOLD = 3
CIRCUIT_COOLDOWN_SECONDS = 30
_CIRCUIT_STATE: dict[str, dict[str, float]] = {}


def _ensure_circuit_closed(operation_name: str) -> None:
    state = _CIRCUIT_STATE.get(operation_name)
    if not state:
        return

    opened_until = state.get("opened_until", 0)
    now = time.monotonic()
    if opened_until > now:
        remaining_seconds = int(opened_until - now)
        raise requests.RequestException(f"{operation_name} 暂时熔断中，请约 {remaining_seconds} 秒后重试")

    if opened_until:
        state["failure_count"] = 0
        state["opened_until"] = 0


def _record_circuit_success(operation_name: str) -> None:
    _CIRCUIT_STATE[operation_name] = {"failure_count": 0, "opened_until": 0}


def _record_circuit_failure(operation_name: str) -> None:
    state = _CIRCUIT_STATE.setdefault(operation_name, {"failure_count": 0, "opened_until": 0})
    failure_count = state.get("failure_count", 0) + 1
    state["failure_count"] = failure_count

    if failure_count >= CIRCUIT_FAILURE_THRESHOLD:
        state["opened_until"] = time.monotonic() + CIRCUIT_COOLDOWN_SECONDS
        logger.warning(
            "%s 连续失败 %s 次，熔断 %s 秒",
            operation_name,
            int(failure_count),
            CIRCUIT_COOLDOWN_SECONDS,
        )


def request_with_retry(
    request_factory: Callable[[], requests.Response],
    *,
    operation_name: str,
    max_attempts: int = 3,
    backoff_seconds: float = 0.5,
) -> requests.Response:
    """
    对 HTTP 请求增加有限次数重试。

    重试范围：
        - 网络异常、连接异常、请求超时等 requests.RequestException。
        - 明确属于临时性失败的 HTTP 状态码：429、5xx 网关/服务错误。

    不处理业务错误：
        例如接口 JSON 里的 code/message 是否成功，仍交给调用方判断。
    """
    _ensure_circuit_closed(operation_name)

    for attempt in range(1, max_attempts + 1):
        try:
            response = request_factory()
            setattr(response, "retry_count", attempt - 1)
            if response.status_code not in RETRYABLE_HTTP_STATUS_CODES:
                _record_circuit_success(operation_name)
                return response

            if attempt == max_attempts:
                _record_circuit_failure(operation_name)
                return response

            logger.warning(
                "%s 请求返回可重试HTTP状态码 %s，准备第 %s/%s 次重试",
                operation_name,
                response.status_code,
                attempt + 1,
                max_attempts,
            )
        except requests.RequestException as exc:
            if attempt == max_attempts:
                _record_circuit_failure(operation_name)
                raise

            logger.warning(
                "%s 请求失败：%s，准备第 %s/%s 次重试",
                operation_name,
                exc,
                attempt + 1,
                max_attempts,
            )

        time.sleep(backoff_seconds * (2 ** (attempt - 1)))

    raise RuntimeError(f"{operation_name} 请求重试状态异常")