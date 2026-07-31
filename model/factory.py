"""模型工厂模块。

按角色从 config/llm.yml 读取模型配置，基于 ChatOpenAI 构造（兼容 DashScope 等 OpenAI 接口）。
"""

import logging
import os
from typing import Optional

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_openai import ChatOpenAI
from utils.config_handler import llm_conf

logger = logging.getLogger(__name__)


def _env_value(name: str) -> Optional[str]:
    value = os.environ.get(name, "").strip()
    return value or None


def _mask_key(raw: Optional[str]) -> str:
    """把 API key 打码（只展示前 4 后 4 位），便于日志自查。"""
    if not raw:
        return "<EMPTY>"
    if len(raw) <= 8:
        return "<*" + "*" * max(0, len(raw) - 2) + ">"
    return f"{raw[:4]}***{raw[-4:]}"


def get_model_config(role: str) -> dict:
    """返回某角色合并 defaults 后的配置字典（含 model_name / context_window 等）。"""
    roles = (llm_conf or {}).get("models") or {}
    defaults = (llm_conf or {}).get("defaults") or {}
    return {**defaults, **(roles.get(role) or {})}


def get_context_window(role: str) -> int:
    """读取角色模型的上下文窗口（tokens）；未配置时返回 32768。"""
    cfg = get_model_config(role)
    raw = cfg.get("context_window")
    try:
        value = int(raw)
        return value if value > 0 else 32768
    except (TypeError, ValueError):
        return 32768


def get_chat_model(role: str, *, streaming: bool | None = None) -> BaseChatModel:
    """Build a chat model for ``role``.

    Default ``streaming=False``: experts use ``.invoke()``; DashScope +
    ``streaming=True`` often yields ``No generations found in stream``.
    Pass ``streaming=True`` only for true token-stream call sites.
    """
    cfg = get_model_config(role)
    model_name = (cfg.get("model_name") or "").strip()
    if not model_name:
        raise ValueError(f"llm.yml missing models.{role}.model_name")
    api_key = _env_value("DASHSCOPE_API_KEY") or _env_value("OPENAI_API_KEY")
    base_url = _env_value("DASHSCOPE_BASE_URL") or _env_value("OPENAI_BASE_URL")
    use_streaming = bool(cfg.get("streaming", False)) if streaming is None else streaming
    kwargs = {
        "model": model_name,
        "api_key": api_key,
        "base_url": base_url,
        "streaming": use_streaming,
        "max_retries": 3,
    }
    if cfg.get("max_output_tokens"):
        kwargs["max_tokens"] = int(cfg["max_output_tokens"])
    if cfg.get("temperature") is not None:
        kwargs["temperature"] = float(cfg["temperature"])
    logger.info(
        "[model.factory] role=%s model=%s context_window=%s",
        role,
        model_name,
        get_context_window(role),
    )
    return ChatOpenAI(**kwargs)


chat_model = get_chat_model("header")
