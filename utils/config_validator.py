"""配置校验模块。

当前校验维度：LLM（主聊天模型）、天气工具、火车票工具、MySQL 数据库。
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

from utils.config_handler import llm_conf


_QWEATHER_PLACEHOLDER_API_KEY = "YOUR_QWEATHER_API_KEY"
_QWEATHER_PLACEHOLDER_API_HOST = "YOUR_QWEATHER_API_HOST"


@dataclass(slots=True)
class ConfigIssue:
    """单条配置问题。"""
    level: str
    category: str
    item: str
    message: str


@dataclass(slots=True)
class ConfigValidationResult:
    """配置校验的汇总结果。"""
    issues: list[ConfigIssue] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """没有 error 级问题就算校验通过。"""
        return not any(issue.level == "error" for issue in self.issues)

    @property
    def error_count(self) -> int:
        return sum(1 for issue in self.issues if issue.level == "error")

    @property
    def warning_count(self) -> int:
        return sum(1 for issue in self.issues if issue.level == "warning")

    def add_error(self, category: str, item: str, message: str) -> None:
        self.issues.append(ConfigIssue(level="error", category=category, item=item, message=message))

    def add_warning(self, category: str, item: str, message: str) -> None:
        self.issues.append(ConfigIssue(level="warning", category=category, item=item, message=message))

    def to_dict(self) -> dict[str, object]:
        """转成字典，方便通过 API 以 JSON 形式返回。"""
        return {
            "ok": self.ok,
            "error_count": self.error_count,
            "warning_count": self.warning_count,
            "issues": [
                {
                    "level": issue.level,
                    "category": issue.category,
                    "item": issue.item,
                    "message": issue.message,
                }
                for issue in self.issues
            ],
        }

    def report(self) -> str:
        """生成人类可读的文本报告。"""
        lines: list[str] = []
        lines.append("===== 畅游中国 · 配置校验报告 =====")
        status_icon = "✅" if self.ok else "❌"
        status_text = "校验通过" if self.ok else "存在错误，请修复后再启动"
        lines.append(f"{status_icon} {status_text}（{self.error_count} 错误 / {self.warning_count} 警告）")

        if self.ok and self.warning_count == 0:
            lines.append("所有必需配置均已就绪，祝您使用愉快！")
            return "\n".join(lines)

        errors = [issue for issue in self.issues if issue.level == "error"]
        warnings = [issue for issue in self.issues if issue.level == "warning"]

        if errors:
            lines.append("---- 错误项（必须修复）----")
            for issue in errors:
                lines.append(f"  [{issue.category}] {issue.item}: {issue.message}")

        if warnings:
            lines.append("---- 警告项（建议关注）----")
            for issue in warnings:
                lines.append(f"  [{issue.category}] {issue.item}: {issue.message}")

        return "\n".join(lines)


def _looks_like_placeholder(value: str, placeholder: str) -> bool:
    """判断配置值是不是用户还没改的占位符。"""
    normalized = (value or "").strip()
    if not normalized:
        return True
    if normalized == placeholder:
        return True
    if normalized.isupper() and "YOUR" in normalized:
        return True
    return False


_LLM_ROLES = ("header", "preference", "traffic_weather", "itinerary", "writer")


def _check_llm(result: ConfigValidationResult) -> None:
    """校验 LLM 聊天模型配置。"""
    category = "LLM"

    api_key = os.getenv("DASHSCOPE_API_KEY", "").strip()
    if not api_key or _looks_like_placeholder(api_key, "YOUR_DASHSCOPE_API_KEY_HERE"):
        result.add_error(
            category,
            "DASHSCOPE_API_KEY",
            "环境变量未设置或仍为占位符。请在 .env 中配置 DASHSCOPE_API_KEY。",
        )

    base_url = os.getenv("DASHSCOPE_BASE_URL", "").strip()
    if not base_url or _looks_like_placeholder(base_url, "YOUR_DASHSCOPE_BASE_URL_HERE"):
        result.add_error(
            category,
            "DASHSCOPE_BASE_URL",
            "环境变量未设置或仍为占位符。请在 .env 中配置 DASHSCOPE_BASE_URL。",
        )

    models_cfg = (llm_conf or {}).get("models") or {}
    for role in _LLM_ROLES:
        role_cfg = models_cfg.get(role) or {}
        model_name = role_cfg.get("model_name")
        if not model_name or not str(model_name).strip():
            result.add_warning(
                category,
                f"models.{role}.model_name",
                f"config/llm.yml 中未配置 models.{role}.model_name。",
            )


def _check_weather(result: ConfigValidationResult) -> None:
    """校验和风天气工具配置（可降级）。"""
    category = "天气"

    env_key = os.getenv("WEATHER_API_KEY", "").strip()
    api_key = env_key

    env_host = os.getenv("WEATHER_API_HOST", "").strip()
    api_host = env_host

    if not api_key or _looks_like_placeholder(api_key, _QWEATHER_PLACEHOLDER_API_KEY):
        result.add_warning(
            category,
            "WEATHER_API_KEY",
            "和风天气 API Key 未设置。天气查询功能不可用。请在 .env 中填 WEATHER_API_KEY。注册地址：https://dev.qweather.com/",
        )

    if not api_host or _looks_like_placeholder(api_host, _QWEATHER_PLACEHOLDER_API_HOST):
        result.add_warning(
            category,
            "WEATHER_API_HOST",
            "和风天气 API Host 未设置。免费版通常是 devapi.qweather.com，付费版是 api.qweather.com。天气查询功能不可用。请在 .env 中填 WEATHER_API_HOST。",
        )


def _check_train(result: ConfigValidationResult) -> None:
    """校验火车票查询工具配置（可降级）。"""
    category = "交通"

    env_appcode = os.getenv("ALIYUN_TRAIN_APPCODE", "").strip()
    appcode = env_appcode

    if not appcode or _looks_like_placeholder(appcode, "YOUR_ALIYUN_TRAIN_APPCODE_HERE"):
        result.add_warning(
            category,
            "ALIYUN_TRAIN_APPCODE",
            "火车票查询 AppCode 未设置。交通查询功能不可用。请在阿里云 API 市场购买「火车票查询」服务后，把 AppCode 填入 .env 的 ALIYUN_TRAIN_APPCODE。",
        )


def _check_database(result: ConfigValidationResult) -> None:
    """校验数据库配置。"""
    category = "数据库"
    db_type = os.getenv("DATABASE_TYPE", "").lower()

    if db_type != "mysql":
        result.add_error(
            category,
            "DATABASE_TYPE",
            "DATABASE_TYPE 未设置或不为 mysql。项目已锁定 MySQL 持久化，请在 .env 中设置 DATABASE_TYPE=mysql。",
        )
        return

    mysql_host = os.getenv("MYSQL_HOST", "").strip()
    if not mysql_host:
        result.add_error(
            category,
            "MYSQL_HOST",
            "MYSQL_HOST 未设置。请在 .env 中配置 MySQL 主机地址。",
        )

    mysql_port = os.getenv("MYSQL_PORT", "").strip()
    if not mysql_port:
        result.add_error(
            category,
            "MYSQL_PORT",
            "MYSQL_PORT 未设置。请在 .env 中配置 MySQL 端口（通常是 3306）。",
        )

    mysql_user = os.getenv("MYSQL_USER", "").strip()
    if not mysql_user:
        result.add_error(
            category,
            "MYSQL_USER",
            "MYSQL_USER 未设置。请在 .env 中配置 MySQL 用户名。",
        )

    mysql_password = os.getenv("MYSQL_PASSWORD", "").strip()
    if not mysql_password:
        result.add_error(
            category,
            "MYSQL_PASSWORD",
            "MYSQL_PASSWORD 未设置。请在 .env 中配置 MySQL 密码。",
        )

    mysql_database = os.getenv("MYSQL_DATABASE", "").strip()
    if not mysql_database:
        result.add_error(
            category,
            "MYSQL_DATABASE",
            "MYSQL_DATABASE 未设置。请在 .env 中配置数据库名称。",
        )


def validate_all_configs() -> ConfigValidationResult:
    """执行全部配置校验，返回汇总结果。"""
    result = ConfigValidationResult()
    _check_llm(result)
    _check_weather(result)
    _check_train(result)
    _check_database(result)
    return result


if __name__ == "__main__":
    validation_result = validate_all_configs()
    print(validation_result.report())
