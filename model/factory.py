import os
from abc import ABC, abstractmethod
from typing import Optional

from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from utils.config_handler import rag_conf

DEFAULT_DASHSCOPE_BASE_URL = "https://ws-yhwshpcezu6wk5m3.cn-beijing.maas.aliyuncs.com/compatible-mode/v1"
DEFAULT_OPENAI_BASE_URL = "https://api.kkrich.ltd/v1"


class BaseModelFactory(ABC):
    @abstractmethod
    def generator(self) -> Optional[Embeddings | BaseChatModel]:
        pass


class ChatModelFactory(BaseModelFactory):
    def generator(self) -> Optional[Embeddings | BaseChatModel]:
        return ChatOpenAI(
            model=rag_conf["chat_model_name"],
            api_key=os.environ.get("OPENAI_API_KEY"),
            base_url=DEFAULT_OPENAI_BASE_URL,
            streaming=True,
        )


class EmbeddingsFactory(BaseModelFactory):
    def generator(self) -> Optional[Embeddings | BaseChatModel]:
        return OpenAIEmbeddings(
            model=rag_conf["embedding_model_name"],
            api_key=os.environ.get("DASHSCOPE_API_KEY"),
            base_url=DEFAULT_DASHSCOPE_BASE_URL,
            check_embedding_ctx_length=False,
        )


chat_model = ChatModelFactory().generator()

embed_model = EmbeddingsFactory().generator()
