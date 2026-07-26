"""模型工厂模块。"""
import os
from abc import ABC, abstractmethod
from typing import Optional

from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from utils.config_handler import rag_conf

OPENAI_BASE_URL_ENV = "OPENAI_BASE_URL"
DASHSCOPE_BASE_URL_ENV = "DASHSCOPE_BASE_URL"


def _env_value(name: str) -> Optional[str]:
    value = os.environ.get(name, "").strip()
    return value or None


class BaseModelFactory(ABC):
    """模型工厂抽象基类。"""

    @abstractmethod
    def generator(self) -> Optional[Embeddings | BaseChatModel]:
        """创建并返回一个模型实例。"""
        pass


class ChatModelFactory(BaseModelFactory):
    """聊天模型工厂类。"""

    def generator(self) -> Optional[Embeddings | BaseChatModel]:
        """创建并返回一个 ChatOpenAI 聊天模型实例。"""
        llm_config = rag_conf.get("llm", {})
        model_name = llm_config.get("model_name") or rag_conf.get("chat_model_name")

        chat_kwargs = {
            "model": model_name,
            "api_key": os.environ.get("OPENAI_API_KEY"),
            "base_url": _env_value(OPENAI_BASE_URL_ENV),
            "streaming": True,
            "max_retries": 3,
        }

        max_output_tokens = llm_config.get("max_output_tokens")
        if max_output_tokens is not None and max_output_tokens > 0:
            chat_kwargs["max_tokens"] = max_output_tokens

        return ChatOpenAI(**chat_kwargs)


class EmbeddingsFactory(BaseModelFactory):
    """向量嵌入模型工厂类。"""

    def generator(self) -> Optional[Embeddings | BaseChatModel]:
        """创建并返回一个 OpenAIEmbeddings 向量嵌入模型实例。"""
        return OpenAIEmbeddings(
            model=rag_conf["embedding_model_name"],
            api_key=os.environ.get("DASHSCOPE_API_KEY"),
            base_url=_env_value(DASHSCOPE_BASE_URL_ENV),
            check_embedding_ctx_length=False,
        )


chat_model = ChatModelFactory().generator()
embed_model = EmbeddingsFactory().generator()
