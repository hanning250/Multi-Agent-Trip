"""
模型工厂模块（Model Factory Module）

本模块使用「工厂设计模式」来创建和管理大语言模型（LLM）实例。
主要包含两个模型：
    1. ChatOpenAI 聊天模型 —— 用于对话生成，通过自定义的 kkrich 代理访问
    2. OpenAIEmbeddings 向量嵌入模型 —— 用于文本向量化，走阿里云 DashScope 兼容模式

工厂模式的好处：
    - 将「模型创建逻辑」和「业务代码」分离，后续更换模型时只需修改工厂类
    - 提供统一的创建接口，便于维护和扩展
    - 在模块底部创建了单例实例（chat_model、embed_model），全局复用，避免重复创建
"""

import os
from abc import ABC, abstractmethod
from typing import Optional

from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from utils.config_handler import rag_conf


# 阿里云 DashScope 的兼容模式 API 地址（用于向量嵌入模型）
DEFAULT_DASHSCOPE_BASE_URL = "https://ws-yhwshpcezu6wk5m3.cn-beijing.maas.aliyuncs.com/compatible-mode/v1"

# 自定义 kkrich 代理的 OpenAI API 地址（用于聊天模型）
DEFAULT_OPENAI_BASE_URL = "https://api.kkrich.ltd/v1"


class BaseModelFactory(ABC):
    """
    模型工厂抽象基类（Abstract Base Class）

    定义了所有模型工厂必须实现的统一接口 generator()。
    使用 ABC（抽象基类）和 abstractmethod（抽象方法装饰器）的目的：
        - 强制子类必须实现 generator() 方法，否则无法实例化
        - 为所有具体工厂提供统一的类型契约，便于类型检查和多态
    """

    @abstractmethod
    def generator(self) -> Optional[Embeddings | BaseChatModel]:
        """
        创建并返回一个模型实例（抽象方法，子类必须实现）

        返回值类型说明（使用了 Python 3.10+ 的联合类型语法 X | Y）：
            - Embeddings:      向量嵌入模型（用于把文本转成向量）
            - BaseChatModel:   聊天模型（用于对话和文本生成）
            - Optional[...]:   表示返回值也可能是 None（创建失败时）

        返回:
            Optional[Embeddings | BaseChatModel]: 创建好的模型实例，失败则返回 None
        """
        pass


class ChatModelFactory(BaseModelFactory):
    """
    聊天模型工厂类（具体工厂）

    负责创建 ChatOpenAI 聊天模型实例。
    继承自 BaseModelFactory，必须实现 generator() 方法。
    """

    def generator(self) -> Optional[Embeddings | BaseChatModel]:
        """
        创建并返回一个 ChatOpenAI 聊天模型实例

        配置参数说明：
            - model:       模型名称，从配置文件 rag_conf 中读取（例如 "gpt-4o-mini"）
            - api_key:     API 密钥，从系统环境变量 OPENAI_API_KEY 中读取
            - base_url:    API 服务地址，使用自定义的 kkrich 代理地址
            - streaming:   是否开启流式输出（True=逐字返回，体验更好）
            - max_tokens:  模型输出的最大 token 数（从 llm.max_output_tokens 读取，防止输出过长）

        兼容旧配置逻辑：
            如果配置文件中没有 llm 字段或 llm.max_output_tokens 未设置，
            则不传入 max_tokens 参数，按原有逻辑运行（不限制输出 token）。

        返回:
            ChatOpenAI: 初始化好的聊天模型实例
        """
        # 从配置中读取 LLM 相关参数（支持嵌套字典 llm 结构）
        # 先尝试从新结构 llm.model_name 读取，读不到则回退到旧字段 chat_model_name
        llm_config = rag_conf.get("llm", {})
        model_name = llm_config.get("model_name") or rag_conf.get("chat_model_name")

        # 构建 ChatOpenAI 的参数字典
        chat_kwargs = {
            "model": model_name,
            "api_key": os.environ.get("OPENAI_API_KEY"),
            "base_url": DEFAULT_OPENAI_BASE_URL,
            "streaming": True,
            "max_retries": 3,
        }

        # 尝试读取输出 token 限制（max_output_tokens）
        # 若配置中存在有效值，则追加到参数字典中
        max_output_tokens = llm_config.get("max_output_tokens")
        if max_output_tokens is not None and max_output_tokens > 0:
            chat_kwargs["max_tokens"] = max_output_tokens

        # 把字典拆包成关键字参数传入 ChatOpenAI 构造函数
        return ChatOpenAI(**chat_kwargs)


class EmbeddingsFactory(BaseModelFactory):
    """
    向量嵌入模型工厂类（具体工厂）

    负责创建 OpenAIEmbeddings 向量嵌入模型实例。
    该模型会把文本转换成高维向量（比如 1536 维的浮点数数组），用于语义相似度检索。
    走阿里云 DashScope 的 OpenAI 兼容模式。
    """

    def generator(self) -> Optional[Embeddings | BaseChatModel]:
        """
        创建并返回一个 OpenAIEmbeddings 向量嵌入模型实例

        配置参数说明：
            - model:       嵌入模型名称，从配置文件 rag_conf 中读取
            - api_key:     DashScope 的 API 密钥，从系统环境变量 DASHSCOPE_API_KEY 中读取
            - base_url:    阿里云 DashScope 的兼容模式 API 地址
            - check_embedding_ctx_length: 是否检查输入文本长度（False=不检查，避免 DashScope 兼容模式的报错）

        返回:
            OpenAIEmbeddings: 初始化好的向量嵌入模型实例
        """
        return OpenAIEmbeddings(
            model=rag_conf["embedding_model_name"],    # 嵌入模型名称，从配置读取
            api_key=os.environ.get("DASHSCOPE_API_KEY"),  # 从环境变量获取 DashScope 的 API Key
            base_url=DEFAULT_DASHSCOPE_BASE_URL,        # 阿里云 DashScope 兼容模式地址
            check_embedding_ctx_length=False,           # 关闭上下文长度检查（DashScope 兼容模式不需要）
        )


# 模块级单例：全局唯一的聊天模型实例
# 在模块被 import 时自动创建，后续代码直接使用 chat_model 即可，无需重复创建
chat_model = ChatModelFactory().generator()

# 模块级单例：全局唯一的向量嵌入模型实例
embed_model = EmbeddingsFactory().generator()
