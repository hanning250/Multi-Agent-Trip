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
