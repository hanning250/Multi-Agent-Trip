"""配置文件读取模块。

Agent 聊天主模型配置：config/llm.yml
系统提示词路径：config/prompts.yml
记忆体系（分层记忆 + Redis + Checkpoint）：config/memory.yml
"""

import yaml
from utils.path_tool import get_abs_path

# 最先加载 .env 文件：确保所有模块 import 时密钥已注入
try:
    from dotenv import load_dotenv
except ImportError:
    raise ImportError(
        "缺少 python-dotenv 依赖。请先执行 `pip install -r requirements.txt`"
    ) from None

import os as _os
from pathlib import Path as _Path

_PROJECT_ROOT = _Path(__file__).resolve().parents[1]
_env_path = _PROJECT_ROOT / ".env"
if _env_path.exists():
    load_dotenv(dotenv_path=_env_path, override=False)
else:
    import warnings as _warnings
    _warnings.warn(
        f"未找到 .env 文件（期望路径：{_env_path}）。"
        "如果通过系统环境变量注入密钥可忽略。",
        stacklevel=2,
    )
del _os, _Path, _PROJECT_ROOT, _env_path


def load_llm_config(config_path: str = get_abs_path("config/llm.yml"), encoding: str = "utf-8"):
    """加载 Agent 主聊天模型配置。"""
    with open(config_path, "r", encoding=encoding) as f:
        return yaml.load(f, Loader=yaml.FullLoader) or {}


def load_prompts_config(config_path: str = get_abs_path("config/prompts.yml"), encoding: str = "utf-8"):
    """加载系统提示词路径配置。"""
    with open(config_path, "r", encoding=encoding) as f:
        return yaml.load(f, Loader=yaml.FullLoader) or {}


def load_memory_config(config_path: str = get_abs_path("config/memory.yml"), encoding: str = "utf-8"):
    """加载记忆体系配置（分层记忆参数 + Redis + Checkpoint + 摘要模型）。

    当 config/memory.yml 不存在时，返回包含安全默认值的空字典，
    避免在 Phase 1 改造阶段因为缺失文件而阻断启动。
    """
    try:
        with open(config_path, "r", encoding=encoding) as f:
            return yaml.load(f, Loader=yaml.FullLoader) or {}
    except FileNotFoundError:
        return {}


llm_conf = load_llm_config()
prompts_conf = load_prompts_config()
memory_conf = load_memory_config()


if __name__ == '__main__':
    print("models.header:", (llm_conf.get("models") or {}).get("header"))
    print("header_prompt_path:", prompts_conf.get("header_prompt_path"))
    print("memory.redis.url:", memory_conf.get("redis", {}).get("url"))
