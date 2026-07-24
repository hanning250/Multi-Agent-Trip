"""
配置文件读取模块
================

本模块负责读取项目 config 目录下的 4 个 YAML 格式配置文件：
    - rag.yml      : RAG（检索增强生成）相关配置
    - chroma.yml   : Chroma 向量数据库相关配置
    - prompts.yml  : 提示词文件路径等配置
    - agent.yml    : Agent 智能体相关配置

使用方法：
    方式一（推荐）：直接导入模块级全局配置字典
        from utils.config_handler import rag_conf, chroma_conf, agent_conf, prompts_conf

    方式二：调用 load_xxx_config 函数，可传入自定义路径
        from utils.config_handler import load_rag_config
        custom_conf = load_rag_config(config_path="自定义路径/my_rag.yml")

说明：
    模块级全局配置字典在模块第一次被导入时自动加载，
    其他模块可直接 import 使用，无需重复调用加载函数。
"""

# 导入 YAML 解析库，用于读取 .yml 格式的配置文件
import yaml
# 导入路径工具，用于获取相对于项目根目录的绝对路径
# （避免因当前工作目录不同导致找不到配置文件的问题）
from utils.path_tool import get_abs_path

# 【关键：最先加载 .env 文件】
# 为什么要放在这里（config_handler 模块最开头）？
#   - 项目里几乎所有模块（model.factory、工具模块、agent_tools）都会
#     先 import config_handler（为了读 rag_conf / agent_conf）。
#   - 把 load_dotenv 放在 config_handler 最顶部，就能保证：
#     任何重组件（RagSummarizeService、ChatOpenAI 工厂、向量库初始化）
#     在执行 os.getenv() 之前，.env 里的密钥已经注入到 os.environ。
#   - override=False 表示：如果系统环境已经设置了同名变量（例如 CI/CD 中注入），
#     优先用系统环境的值，不被 .env 覆盖。这是 dotenv 的业界默认行为。
try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - 防御性分支：如果用户忘记装依赖，给出明确提示
    raise ImportError(
        "缺少 python-dotenv 依赖。请先执行 `pip install -r requirements.txt`，"
        "然后把项目根目录下的 .env.example 复制为 .env 并填入密钥。"
    ) from None

import os as _os
from pathlib import Path as _Path

_PROJECT_ROOT = _Path(__file__).resolve().parents[1]  # utils/.. = 项目根
_env_path = _PROJECT_ROOT / ".env"
if _env_path.exists():
    load_dotenv(dotenv_path=_env_path, override=False)
else:
    # 允许无 .env 文件启动（例如纯系统环境变量注入的部署场景），
    # 只打印一条提示，不报错。后续 config_validator 会判断到底缺不缺。
    import warnings as _warnings
    _warnings.warn(
        f"未找到 .env 文件（期望路径：{_env_path}）。"
        "如果你是通过系统环境变量直接注入密钥，可以忽略。"
        "否则请复制 .env.example 为 .env 后再启动。",
        stacklevel=2,
    )
# 清理临时别名，避免污染 config_handler 的公共命名空间
del _os, _Path, _PROJECT_ROOT, _env_path


def load_rag_config(config_path: str = get_abs_path("config/rag.yml"), encoding: str = "utf-8"):
    """
    加载 RAG（检索增强生成）相关配置文件。

    参数说明：
        config_path (str): 配置文件的路径，默认为项目根目录下的 config/rag.yml
        encoding (str)   : 读取文件时使用的编码格式，默认使用 UTF-8

    返回值：
        dict: 解析后的 YAML 配置字典，键值对对应配置文件中的各项设置
    """
    # 以只读模式打开配置文件
    # 使用 with 语句可以确保文件在读取完成后自动关闭，防止资源泄露
    with open(config_path, "r", encoding=encoding) as f:
        # yaml.FullLoader 是安全的加载器，可以加载标准的 YAML 数据类型
        # （不支持任意 Python 对象，避免潜在的安全风险）
        return yaml.load(f, Loader=yaml.FullLoader)


def load_chroma_config(config_path: str = get_abs_path("config/chroma.yml"), encoding: str = "utf-8"):
    """
    加载 Chroma 向量数据库相关配置文件。

    参数说明：
        config_path (str): 配置文件的路径，默认为项目根目录下的 config/chroma.yml
        encoding (str)   : 读取文件时使用的编码格式，默认使用 UTF-8

    返回值：
        dict: 解析后的 YAML 配置字典，包含集合名称、持久化路径等 Chroma 配置
    """
    with open(config_path, "r", encoding=encoding) as f:
        return yaml.load(f, Loader=yaml.FullLoader)


def load_prompts_config(config_path: str = get_abs_path("config/prompts.yml"), encoding: str = "utf-8"):
    """
    加载提示词（Prompt）相关配置文件。

    参数说明：
        config_path (str): 配置文件的路径，默认为项目根目录下的 config/prompts.yml
        encoding (str)   : 读取文件时使用的编码格式，默认使用 UTF-8

    返回值：
        dict: 解析后的 YAML 配置字典，包含各提示词文本文件的存放路径等配置
    """
    with open(config_path, "r", encoding=encoding) as f:
        return yaml.load(f, Loader=yaml.FullLoader)


def load_agent_config(config_path: str = get_abs_path("config/agent.yml"), encoding: str = "utf-8"):
    """
    加载 Agent 智能体相关配置文件。

    参数说明：
        config_path (str): 配置文件的路径，默认为项目根目录下的 config/agent.yml
        encoding (str)   : 读取文件时使用的编码格式，默认使用 UTF-8

    返回值：
        dict: 解析后的 YAML 配置字典，包含模型选择、工具配置等 Agent 相关参数
    """
    with open(config_path, "r", encoding=encoding) as f:
        return yaml.load(f, Loader=yaml.FullLoader)


# ========== 模块级全局配置实例（在模块第一次导入时自动加载） ==========
# 设计意图：
#   其他模块只需执行 `from utils.config_handler import rag_conf` 即可直接使用配置，
#   而无需每次都调用 load_xxx_config() 函数，简化使用方式。
#
# 注意事项：
#   这些字典在模块导入时就完成了读取，若修改了 YAML 文件内容，
#   需要重启程序才能生效（因为它们是一次性加载的）。

# RAG 检索增强生成配置
rag_conf = load_rag_config()


def _validate_llm_context_budget(conf: dict) -> None:
    """
    校验 LLM 上下文窗口预算是否安全（修复 P2：让 llm.context_window 真正参与约束）。

    校验公式：
        rag.max_context_tokens + llm.max_output_tokens + RESERVED_PROMPT_TOKENS < llm.context_window

    各部分含义：
        - rag.max_context_tokens  : RAG 参考资料占用的 token 预算
        - llm.max_output_tokens   : LLM 输出占用的 token 预算
        - RESERVED_PROMPT_TOKENS  : 系统提示词 + 用户输入 + 历史消息的保守预留（约 2000 tokens）
        - llm.context_window      : 模型上下文窗口总上限

    为什么要在加载配置时就校验（fail-fast）：
        超窗问题通常在运行时才会以「LLM 返回 400 / 截断输出」的形式暴露，定位成本高。
        在 import 阶段就做静态校验，不合法直接抛出错误，能避免上线后才发现问题。

    参数:
        conf (dict): 已经加载好的 rag_conf 配置字典
    """
    import warnings

    # 保守预留 token：系统提示词 + 用户问题 + 少量对话历史
    # 不写死在 yml 中是因为它与模型/业务强相关，且初学者一般不需要改
    RESERVED_PROMPT_TOKENS = 2000

    # 若配置中缺少新字段（旧配置兼容），直接跳过校验，不影响已有代码
    llm_cfg = conf.get("llm") or {}
    rag_cfg = conf.get("rag") or {}
    context_window = llm_cfg.get("context_window")
    max_output_tokens = llm_cfg.get("max_output_tokens")
    max_context_tokens = rag_cfg.get("max_context_tokens")

    if context_window is None or max_output_tokens is None or max_context_tokens is None:
        return

    # 计算当前配置合计占用
    total_budget = int(max_context_tokens) + int(max_output_tokens) + RESERVED_PROMPT_TOKENS
    if total_budget >= int(context_window):
        raise ValueError(
            "[RAG预算校验失败] LLM 上下文窗口不足：\n"
            f"  - llm.context_window      = {context_window} tokens\n"
            f"  - rag.max_context_tokens  = {max_context_tokens} tokens（RAG参考资料）\n"
            f"  - llm.max_output_tokens   = {max_output_tokens} tokens（模型输出）\n"
            f"  - reserved_prompt_tokens  = {RESERVED_PROMPT_TOKENS} tokens（系统提示+用户输入预留）\n"
            f"  - 合计                    = {total_budget} tokens\n"
            f"  请调小 rag.max_context_tokens 或 llm.max_output_tokens，"
            f"保证 合计 < context_window。推荐：max_context_tokens ≤ context_window * 0.6"
        )

    # 如果预算占比过高（>75%），只打告警不抛错，给后续 hybrid recall / rerank 留出冗余
    if total_budget >= int(context_window) * 0.75:
        warnings.warn(
            f"[RAG预算告警] 上下文窗口占用率较高："
            f"{total_budget}/{context_window} tokens（{total_budget/int(context_window)*100:.1f}%），"
            f"后续若要增加 hybrid recall / rerank 的上下文，请适当调小 rag.max_context_tokens。"
        )


# 在 rag_conf 加载完成后立即执行上下文预算校验（fail-fast）
_validate_llm_context_budget(rag_conf)

# Chroma 向量数据库配置
chroma_conf = load_chroma_config()

# Agent 智能体配置
agent_conf = load_agent_config()

# 提示词路径配置
prompts_conf = load_prompts_config()


# 当直接运行本文件（而不是被其他模块导入时），执行以下测试代码
# 运行方式：在项目根目录下执行 `python -m utils.config_handler`
if __name__ == '__main__':
    # 输出 Chroma 配置中的集合名称，用于验证配置文件是否正确加载
    print(chroma_conf["collection_name"])
