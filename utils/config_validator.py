"""
配置校验模块
============

本模块负责在服务启动时，对四大类配置做静态校验：
    1. LLM 聊天模型配置（OPENAI_API_KEY、模型名称）
    2. 天气工具配置（WEATHER_API_KEY、WEATHER_API_HOST）
    3. 交通工具配置（ALIYUN_TRAIN_APPCODE）
    4. RAG 相关配置（DASHSCOPE_API_KEY、向量模型名、Rerank 模型名）

为什么需要单独做校验（而不是等到调用时才报错）：
    - 配置缺失属于"启动即应发现"的问题，fail-fast 比用户聊天时才报错体验更好
    - 打印成结构化报告，初学者一眼就能看到"哪些没配、去哪里配"
    - 区分 error / warning 两级：error 会阻断启动，warning 只打印告警（例如 Rerank 未启用）

使用方式：
    from utils.config_validator import validate_all_configs, ConfigValidationResult
    result = validate_all_configs()
    if not result.ok:
        print(result.report())
        sys.exit(1)
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

from utils.config_handler import rag_conf


# ---------- 占位符常量：和各工具模块中保持一致，用于判断"用户是不是还没填" ----------
_QWEATHER_PLACEHOLDER_API_KEY = "YOUR_QWEATHER_API_KEY"
_QWEATHER_PLACEHOLDER_API_HOST = "YOUR_QWEATHER_API_HOST"


@dataclass(slots=True)
class ConfigIssue:
    """
    单条配置问题。

    属性：
        level   : "error" 或 "warning"
                  error   = 缺少关键配置，会导致对应工具不可用，建议阻断启动
                  warning = 非关键项缺失或配置不推荐，不阻断但需要关注
        category: 配置所属大类："LLM" / "天气" / "交通" / "RAG"
        item    : 具体配置项名称（例如 "OPENAI_API_KEY"）
        message : 给人看的中文提示，包括"怎么修"的指引
    """
    level: str
    category: str
    item: str
    message: str


@dataclass(slots=True)
class ConfigValidationResult:
    """
    配置校验的汇总结果。

    属性：
        issues: 收集到的所有问题列表
    """
    issues: list[ConfigIssue] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """没有 error 级问题就算校验通过（warning 可以存在）。"""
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
        """
        转成字典，方便通过 /api/health 接口以 JSON 形式返回给前端或运维脚本。

        返回结构：
            {
                "ok": True/False,
                "error_count": 0,
                "warning_count": 0,
                "issues": [
                    {"level": "error", "category": "LLM", "item": "OPENAI_API_KEY", "message": "..."},
                    ...
                ]
            }
        """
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
        """
        生成人类可读的文本报告（用于在终端启动时打印）。

        示例输出：
            ===== 畅游中国 · 配置校验报告 =====
            ✅ 校验通过（0 错误 / 1 警告）
            ---- 警告项 ----
              [RAG] rerank.enabled: 当前未启用 Rerank，检索质量可能下降
        """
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
    """
    简单判断：配置值是不是用户还没改的占位符。

    判断规则（宽松）：
        - 去掉首尾空格后，全部是大写字母 + 数字 + 下划线（形如 YOUR_XXX_KEY）
        - 或显式等于我们约定的占位符字符串
    """
    normalized = (value or "").strip()
    if not normalized:
        return True
    if normalized == placeholder:
        return True
    # 启发式：全大写 + 含 YOUR 字样 = 基本可以认为是占位符
    if normalized.isupper() and "YOUR" in normalized:
        return True
    return False


# ==================== 分模块校验函数 ====================

def _check_llm(result: ConfigValidationResult) -> None:
    """
    校验 LLM 聊天模型配置。

    检查项：
        1. 环境变量 OPENAI_API_KEY 是否设置且不是占位符
        2. rag.yml 中 llm.model_name / chat_model_name 是否有值
    """
    category = "LLM"

    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key or _looks_like_placeholder(api_key, "YOUR_OPENAI_API_KEY_HERE"):
        result.add_error(
            category,
            "OPENAI_API_KEY",
            "环境变量未设置或仍为占位符。请在项目根目录复制 .env 为 .env，填入从 https://api.kkrich.ltd 获取的 API Key。",
        )

    base_url = os.getenv("OPENAI_BASE_URL", "").strip()
    if not base_url or _looks_like_placeholder(base_url, "YOUR_OPENAI_BASE_URL_HERE"):
        result.add_error(
            category,
            "OPENAI_BASE_URL",
            "环境变量未设置或仍为占位符。请在 .env 中配置 OPENAI_BASE_URL。",
        )

    llm_cfg = rag_conf.get("llm") or {}
    model_name = llm_cfg.get("model_name") or rag_conf.get("chat_model_name")
    if not model_name or not str(model_name).strip():
        result.add_error(
            category,
            "llm.model_name",
            "config/rag.yml 中未配置 llm.model_name（或旧字段 chat_model_name）。请填入模型名，例如 gpt-5.5。",
        )


def _check_weather(result: ConfigValidationResult) -> None:
    """
    校验和风天气工具配置（可降级：缺配置不阻断启动，只打 warning）。

    降级原因：
        天气工具属于"可选增强能力"。缺 API Key 时，聊天仍可用，
        Agent 会通过 RAG 知识库中的旅行攻略、景点信息回答（或直接提示"未配置天气"），
        而不是整个服务无法启动。这种极端情况。
    """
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
    """
    校验火车票查询工具配置（可降级：缺配置不阻断启动）。
    """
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
    """
    校验数据库配置。

    检查逻辑：
        - DATABASE_TYPE 必须为 mysql（项目已锁定 MySQL，不再支持 JSON/SQLite 回退）
        - DATABASE_TYPE 缺失或非 mysql 时阻断启动（error）
        - MySQL 连接配置（host/port/user/password/database）任一缺失都阻断启动
    """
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


def _check_rag(result: ConfigValidationResult) -> None:
    """
    校验 RAG 相关配置（可降级：缺配置不阻断启动）。

    降级逻辑：
        - DASHSCOPE_API_KEY 缺失：向量嵌入和 Rerank 都不可用 → RAG 工具会
          直接返回"未检索到资料"类提示，但纯 LLM 对话依旧可用。
        - Rerank 未启用 / 参数异常：只影响检索排序质量，不影响聊天链路。
    """
    category = "RAG"

    dashscope_key = os.getenv("DASHSCOPE_API_KEY", "").strip()
    if not dashscope_key or _looks_like_placeholder(dashscope_key, "YOUR_DASHSCOPE_API_KEY_HERE"):
        result.add_warning(
            category,
            "DASHSCOPE_API_KEY",
            "阿里云 DashScope API Key 未设置。RAG 知识库检索和 Rerank 功能不可用（纯对话仍可用）。请到 https://dashscope.console.aliyun.com/ 创建 API-KEY 并填入 .env。",
        )

    dashscope_base_url = os.getenv("DASHSCOPE_BASE_URL", "").strip()
    if not dashscope_base_url or _looks_like_placeholder(dashscope_base_url, "YOUR_DASHSCOPE_BASE_URL_HERE"):
        result.add_warning(
            category,
            "DASHSCOPE_BASE_URL",
            "阿里云 DashScope 兼容模式 Base URL 未设置。RAG 向量嵌入调用可能不可用。请在 .env 中配置 DASHSCOPE_BASE_URL。",
        )

    embed_model = rag_conf.get("embedding_model_name")
    if not embed_model or not str(embed_model).strip():
        result.add_warning(
            category,
            "embedding_model_name",
            "config/rag.yml 中 embedding_model_name 为空。即使后续配置好了 DashScope Key，RAG 检索也因缺嵌入模型名无法工作。",
        )

    retrieval_cfg = rag_conf.get("retrieval") or {}
    rerank_cfg = rag_conf.get("rerank") or {}

    rerank_enabled = bool(rerank_cfg.get("enabled", True))
    if not rerank_enabled:
        result.add_warning(
            category,
            "rerank.enabled",
            "当前未启用 Rerank（rerank.enabled=false），双路召回候选不会做相关性精排，检索质量可能下降。建议保持启用。",
        )
    else:
        rerank_model = rerank_cfg.get("model")
        if not rerank_model or not str(rerank_model).strip():
            result.add_warning(
                category,
                "rerank.model",
                "Rerank 已启用但 rerank.model 为空。Rerank 调用会在 fail_open=true 时自动回退到 RRF 顺序。建议填 qwen3-rerank。",
            )

        api_key_env_name = str(rerank_cfg.get("api_key_env") or "DASHSCOPE_API_KEY")
        if not os.getenv(api_key_env_name, "").strip():
            result.add_warning(
                category,
                f"rerank.api_key_env({api_key_env_name})",
                f"Rerank 的 api_key_env 指向环境变量 {api_key_env_name}，但该变量未设置。Rerank 将在 fail_open=true 时回退到 RRF 顺序。",
            )

        provider = str(rerank_cfg.get("provider", "api")).lower()
        endpoint_env_name = "DASHSCOPE_RERANK_ENDPOINT" if provider == "dashscope" else "COMPATIBLE_RERANK_ENDPOINT"
        if not os.getenv(endpoint_env_name, "").strip():
            result.add_warning(
                category,
                endpoint_env_name,
                f"当前 rerank.provider={provider}，但环境变量 {endpoint_env_name} 未设置。Rerank 将在 fail_open=true 时回退到 RRF 顺序。",
            )

        rerank_top_k = rerank_cfg.get("top_k")
        fusion_top_k = retrieval_cfg.get("fusion_top_k")
        if isinstance(rerank_top_k, int) and isinstance(fusion_top_k, int) and rerank_top_k < fusion_top_k:
            result.add_warning(
                category,
                "rerank.top_k < retrieval.fusion_top_k",
                f"Rerank 送排数 {rerank_top_k} 小于融合候选数 {fusion_top_k}，部分候选会在 Rerank 前被截断，浪费召回预算。建议 rerank.top_k >= fusion_top_k。",
            )

    final_top_k = retrieval_cfg.get("final_top_k")
    rag_top_k = rag_conf.get("rag", {}).get("top_k")
    if isinstance(final_top_k, int) and isinstance(rag_top_k, int) and final_top_k != rag_top_k:
        result.add_warning(
            category,
            "final_top_k vs rag.top_k",
            f"retrieval.final_top_k({final_top_k}) 与 rag.top_k({rag_top_k}) 不一致，实际生效的是前者。建议两个值保持相同以避免困惑。",
        )


# ==================== 对外主入口 ====================

def validate_all_configs() -> ConfigValidationResult:
    """
    执行全部配置校验，返回汇总结果。

    使用示例：
        result = validate_all_configs()
        print(result.report())
        if not result.ok:
            sys.exit(1)
    """
    result = ConfigValidationResult()
    _check_llm(result)
    _check_weather(result)
    _check_train(result)
    _check_database(result)
    _check_rag(result)
    return result


# 当直接运行本文件时，执行一次完整校验并打印报告
# 运行命令：python -m utils.config_validator
if __name__ == "__main__":
    validation_result = validate_all_configs()
    print(validation_result.report())
