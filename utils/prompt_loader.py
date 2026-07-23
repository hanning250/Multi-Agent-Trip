"""
提示词文件加载模块
==================

本模块负责从 prompts 目录下读取纯文本格式的提示词（Prompt）文件，
为 Agent 系统和 RAG 模块提供可直接使用的提示词字符串。

本项目将提示词与代码分离管理：
    - 提示词的「文件路径」存放在 config/prompts.yml 中（可按需修改）
    - 提示词的「实际内容」存放在 prompts/ 目录下的纯文本 .txt 文件中
    - 代码通过本模块间接读取，而不是把提示词硬编码在 Python 源文件里

这样设计的好处：
    1. 提示词通常很长，放在独立的 .txt 文件中更易阅读、编辑和版本对比
    2. 修改提示词无需改动 Python 代码，避免引入不必要的回归风险
    3. 非技术人员（如产品/运营同学）也可以直接修改提示词文件

本模块提供两个加载函数：
    - load_system_prompts()  : 加载 Agent 的系统提示词（main_prompt.txt）
    - load_rag_prompts()     : 加载 RAG 知识库总结用的提示词模板（rag_summarize.txt）
"""

# 导入配置字典，从中读取各提示词文本文件的存放路径
from utils.config_handler import prompts_conf
# 导入绝对路径工具，将相对于项目根目录的路径转为绝对路径
from utils.path_tool import get_abs_path
# 导入统一日志记录器，用于记录加载过程中出现的错误
from utils.logger_handler import logger


def load_system_prompts():
    """
    加载 Agent 的「系统提示词」（System Prompt）。

    系统提示词是什么？
        在大模型对话中，「系统提示词」是整个对话开始前先发给模型的第一条消息，
        用来定义 AI 的身份、行为准则、输出格式、能力边界等。
        例如："你是一个专业的旅行规划助手，请用中文回答..."

    文件路径来源：
        并不是在代码中写死的，而是从 prompts_conf（由 config/prompts.yml 加载而来）
        中读取键 main_prompt_path 对应的值。

    错误处理：
        函数对「配置缺失」和「文件读取失败」两种错误分别捕获并打印日志，
        然后继续 raise 抛出异常（而不是吞掉），保证上层调用方能感知到失败。

    返回值：
        str: 提示词文本文件的完整内容（通常是多行字符串）
    """
    # ========== 第一步：从配置中读取提示词文件的路径 ==========
    try:
        # prompts_conf["main_prompt_path"] 的值通常类似 "prompts/main_prompt.txt"
        # 再用 get_abs_path() 把相对项目根目录的路径转成绝对路径
        system_prompt_path = get_abs_path(prompts_conf["main_prompt_path"])
    except KeyError as e:
        # 如果 prompts_conf 中找不到 main_prompt_path 这个键
        # 说明 config/prompts.yml 中缺少该项配置
        logger.error(f"[load_system_prompts]在yaml配置项中没有main_prompt_path配置项")
        # 记录日志后继续抛出异常，让上层知道加载失败了
        raise e

    # ========== 第二步：读取提示词文本文件的内容 ==========
    try:
        # 以只读模式、UTF-8 编码打开文件，读取全部内容并返回
        # 提示词一般都不大，直接一次性 read() 即可
        return open(system_prompt_path, "r", encoding="utf-8").read()
    except Exception as e:
        # 读取过程中可能出现的异常：
        #   - FileNotFoundError : 文件不存在（路径配置错误或文件被删除）
        #   - UnicodeDecodeError: 文件编码不是 UTF-8
        #   - PermissionError   : 没有权限读取文件
        logger.error(f"[load_system_prompts]解析系统提示词出错，{str(e)}")
        raise e


def load_rag_prompts():
    """
    加载 RAG（检索增强生成）模块使用的「文档总结提示词模板」。

    什么时候用到？
        在 RAG 流程中，从向量数据库检索出来的文档片段往往比较长且内容散，
        需要先让大模型按照指定模板对检索到的内容做一次整理/总结，
        然后再交给 Agent 生成最终回答。这个函数加载的就是整理时用的 Prompt 模板。

    文件路径来源：
        从 prompts_conf（由 config/prompts.yml 加载而来）
        中读取键 rag_summarize_prompt_path 对应的值。

    返回值：
        str: RAG 总结提示词模板的完整文本内容，通常其中包含占位符
             （例如 {context}、{question}），使用时会被替换成实际数据
    """
    # ========== 第一步：从配置中读取 RAG 提示词文件的路径 ==========
    try:
        # 读取配置项并拼接成绝对路径
        rag_prompt_path = get_abs_path(prompts_conf["rag_summarize_prompt_path"])
    except KeyError as e:
        # 配置中缺少 rag_summarize_prompt_path 键时的错误处理
        logger.error(f"[load_rag_prompts]在yaml配置项中没有rag_summarize_prompt_path配置项")
        raise e

    # ========== 第二步：读取提示词文本文件的内容 ==========
    try:
        # UTF-8 编码读取，确保中文不会乱码
        return open(rag_prompt_path, "r", encoding="utf-8").read()
    except Exception as e:
        # 读取失败时记录日志并继续抛出异常
        logger.error(f"[load_rag_prompts]解析RAG提示词出错，{str(e)}")
        raise e
