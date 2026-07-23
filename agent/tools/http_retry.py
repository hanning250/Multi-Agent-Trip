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
    for attempt in range(1, max_attempts + 1):
        try:
            response = request_factory()
            if response.status_code not in RETRYABLE_HTTP_STATUS_CODES:
                return response

            if attempt == max_attempts:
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