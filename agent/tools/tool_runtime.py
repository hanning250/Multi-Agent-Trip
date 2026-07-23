"""
Agent 工具运行时稳定性封装。

该模块只放横切能力：结果标准化、耗时统计、trace_id、健康检查。
工具自己的业务逻辑仍留在原工具模块内，避免稳定性逻辑污染业务代码。
"""

from __future__ import annotations

import time
import uuid
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from langchain_core.runnables import RunnableConfig

from utils.logger_handler import logger


ToolStatus = Literal["success", "error"]


@dataclass(slots=True)
class ToolResult:
    """工具调用的内部标准结果；Agent 仍接收原始字符串，避免改变现有行为。"""

    ok: bool
    tool: str
    message: str
    status: ToolStatus
    error_type: str | None = None
    retryable: bool = False
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def get_trace_id(config: RunnableConfig | None = None) -> str:
    """从 LangChain config 中读取 trace_id；缺失时生成一个短 ID。"""
    configurable = (config or {}).get("configurable", {})
    trace_id = str(configurable.get("trace_id") or "").strip()
    if trace_id:
        return trace_id
    return uuid.uuid4().hex[:12]


def classify_tool_error(exc: Exception) -> tuple[str, bool]:
    """按最小规则给工具异常分类，方便日志和后续降级策略使用。"""
    error_name = type(exc).__name__
    retryable_names = {
        "Timeout",
        "ConnectTimeout",
        "ReadTimeout",
        "ConnectionError",
        "HTTPError",
        "RequestException",
    }
    return error_name, error_name in retryable_names


def normalize_tool_success(tool_name: str, result: Any, elapsed_ms: int) -> ToolResult:
    return ToolResult(
        ok=True,
        tool=tool_name,
        message=str(result),
        status="success",
        meta={"latency_ms": elapsed_ms},
    )


def normalize_tool_error(tool_name: str, exc: Exception, elapsed_ms: int) -> ToolResult:
    error_type, retryable = classify_tool_error(exc)
    return ToolResult(
        ok=False,
        tool=tool_name,
        message=str(exc),
        status="error",
        error_type=error_type,
        retryable=retryable,
        meta={"latency_ms": elapsed_ms},
    )


def run_tool_with_monitoring(
    *,
    tool_name: str,
    trace_id: str,
    kwargs: dict[str, Any],
    call: Callable[[], Any],
) -> Any:
    """
    执行工具并记录统一日志。

    返回值保持为原工具返回，避免改变 Agent 已有上下文协议。
    标准 ToolResult 只写入日志，作为稳定性和排障依据。
    """
    start = time.perf_counter()
    logger.info(
        "[工具监控] 链路ID=%s｜工具=%s｜开始执行｜参数=%s",
        trace_id,
        tool_name,
        kwargs,
    )

    try:
        result = call()
        elapsed_ms = int((time.perf_counter() - start) * 1000)
        tool_result = normalize_tool_success(tool_name, result, elapsed_ms)
        logger.info(
            "[工具监控] 链路ID=%s｜工具=%s｜执行成功｜耗时=%sms",
            trace_id,
            tool_name,
            elapsed_ms,
        )
        logger.debug("[工具监控] 链路ID=%s｜标准结果=%s", trace_id, tool_result.to_dict())
        return result
    except Exception as exc:
        elapsed_ms = int((time.perf_counter() - start) * 1000)
        tool_result = normalize_tool_error(tool_name, exc, elapsed_ms)
        logger.error(
            "[工具监控] 链路ID=%s｜工具=%s｜执行失败｜错误类型=%s｜可重试=%s｜耗时=%sms｜原因=%s",
            trace_id,
            tool_name,
            tool_result.error_type,
            "是" if tool_result.retryable else "否",
            elapsed_ms,
            tool_result.message,
        )
        raise


async def arun_tool_with_monitoring(
    *,
    tool_name: str,
    trace_id: str,
    kwargs: dict[str, Any],
    call: Callable[[], Any],
) -> Any:
    """异步版工具监控包装。"""
    start = time.perf_counter()
    logger.info(
        "[工具监控] 链路ID=%s｜工具=%s｜开始执行｜参数=%s",
        trace_id,
        tool_name,
        kwargs,
    )

    try:
        result = await call()
        elapsed_ms = int((time.perf_counter() - start) * 1000)
        tool_result = normalize_tool_success(tool_name, result, elapsed_ms)
        logger.info(
            "[工具监控] 链路ID=%s｜工具=%s｜执行成功｜耗时=%sms",
            trace_id,
            tool_name,
            elapsed_ms,
        )
        logger.debug("[工具监控] 链路ID=%s｜标准结果=%s", trace_id, tool_result.to_dict())
        return result
    except Exception as exc:
        elapsed_ms = int((time.perf_counter() - start) * 1000)
        tool_result = normalize_tool_error(tool_name, exc, elapsed_ms)
        logger.error(
            "[工具监控] 链路ID=%s｜工具=%s｜执行失败｜错误类型=%s｜可重试=%s｜耗时=%sms｜原因=%s",
            trace_id,
            tool_name,
            tool_result.error_type,
            "是" if tool_result.retryable else "否",
            elapsed_ms,
            tool_result.message,
        )
        raise