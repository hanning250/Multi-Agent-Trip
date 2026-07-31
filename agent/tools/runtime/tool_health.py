"""Agent 工具健康检查。"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass


@dataclass(slots=True)
class ToolHealth:
    tool: str
    ok: bool
    message: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


_HEALTH_CHECKS: dict[str, Callable[[], ToolHealth]] = {}


def register_tool_health(tool_name: str, check: Callable[[], ToolHealth]) -> None:
    _HEALTH_CHECKS[tool_name] = check


def check_tool_health(tool_name: str) -> ToolHealth:
    check = _HEALTH_CHECKS.get(tool_name)
    if check is None:
        return ToolHealth(tool=tool_name, ok=True, message="未注册健康检查，按可调用处理")

    try:
        return check()
    except Exception as exc:
        return ToolHealth(tool=tool_name, ok=False, message=f"健康检查异常：{exc}")


def check_all_tool_health() -> list[ToolHealth]:
    return [check_tool_health(tool_name) for tool_name in sorted(_HEALTH_CHECKS)]
