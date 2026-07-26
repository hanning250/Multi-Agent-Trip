"""RAG 总结服务模块。"""

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser

from rag.context_budget import build_context_with_budget
from rag.hybrid_retriever import HybridRetriever
from rag.vector_store import VectorStoreService
from utils.config_handler import rag_conf
from utils.prompt_loader import load_rag_prompts
from langchain_core.prompts import PromptTemplate
from model.factory import chat_model
from utils.logger_handler import logger


class RagSummarizeService:
    """RAG 总结服务类。"""

    def __init__(self):
        """初始化方法。"""
        self.vector_store = VectorStoreService()

        self.hybrid_retriever = HybridRetriever(vector_store_service=self.vector_store)

        self.retriever = self.vector_store.get_retriever()

        self.prompt_text = load_rag_prompts()

        self.prompt_template = PromptTemplate.from_template(self.prompt_text)

        self.model = chat_model

        self.chain = self._init_chain()

    def _init_chain(self):
        """初始化 LCEL 调用链。"""
        return self.prompt_template | self.model | StrOutputParser()

    def retriever_docs(self, query: str) -> list[Document]:
        """检索与用户问题最相关的参考资料。"""
        return self.hybrid_retriever.retrieve_documents(query)

    def rag_summarize(self, query: str) -> str:
        """执行完整的 RAG 问答流程。"""
        context_docs = self.retriever_docs(query)

        rag_config = rag_conf.get("rag", {})
        max_context_tokens = rag_config.get("max_context_tokens")

        if max_context_tokens is not None and max_context_tokens > 0:
            context, used_tokens, included_count = build_context_with_budget(
                docs=context_docs,
                max_context_tokens=max_context_tokens,
            )
            logger.info(
                f"[RAG预算] 检索到 {len(context_docs)} 条资料，"
                f"实际纳入 {included_count} 条，"
                f"估算占用 {used_tokens}/{max_context_tokens} tokens"
            )
        else:
            context = ""
            counter = 0
            for doc in context_docs:
                counter += 1
                context += f"【参考资料{counter}】: 参考资料：{doc.page_content} | 参考元数据：{doc.metadata}\n"

        return self.chain.invoke(
            {
                "input": query,
                "context": context,
            }
        )


if __name__ == '__main__':
    rag = RagSummarizeService()

    print(rag.rag_summarize("小户型适合哪些扫地机器人"))
