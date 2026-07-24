"""
RAG 总结服务模块（RAG Summarize Service Module）

RAG = Retrieval-Augmented Generation（检索增强生成）
本模块实现了完整的 RAG 问答流程：
    步骤1（检索 Retrieval）：根据用户的问题，从 Chroma 向量数据库中检索出最相关的参考资料
    步骤2（增强 Augmented）：把「用户问题」和「检索到的参考资料」拼接成一个完整的 Prompt
    步骤3（生成 Generation）：把 Prompt 发送给大语言模型（LLM），让模型基于参考资料给出总结回答

核心技术：LangChain Expression Language（LCEL）链式调用
    写法：chain = prompt | model | output_parser
    含义：把上一步的输出自动作为下一步的输入，形成一条处理流水线
"""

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
    """
    RAG 总结服务类

    封装了完整的「检索 -> 拼装提示词 -> 调用大模型 -> 解析结果」流程。
    外部代码只需要实例化此类，调用 rag_summarize(query) 即可完成一次 RAG 问答。

    典型使用方式：
        rag = RagSummarizeService()
        answer = rag.rag_summarize("小户型适合哪些扫地机器人？")
        print(answer)
    """

    def __init__(self):
        """
        初始化方法（构造函数）

        在创建 RagSummarizeService 实例时自动调用，完成以下准备工作：
            1. 初始化向量存储服务（与 HybridRetriever 共享，避免重复连接 Chroma）
            2. 初始化 HybridRetriever（混合检索编排器：BM25 + 向量双路 → RRF → Rerank → ScoreGuard）
            3. 加载并创建提示词模板（告诉模型该如何回答）
            4. 绑定聊天模型（大语言模型，负责生成回答）
            5. 初始化 LCEL 调用链（把以上组件串起来）

        变更说明（Hybrid Recall + Rerank 改造）：
            - 旧版：self.retriever 是向量单路检索器，检索逻辑在 retriever_docs() 中调用
            - 新版：self.hybrid_retriever 是混合检索编排器，retriever_docs() 内部改调它
            - self.vector_store 仍然保留，因为其他模块（如 vector_store.load_document()
              单独调用时需要一个现成的服务实例）
        """
        # 步骤1：初始化向量存储服务（连接到 Chroma 向量数据库）
        self.vector_store = VectorStoreService()

        # 步骤2：创建 HybridRetriever（混合检索编排器）
        #   - 把已有的 vector_store 传进去，让 HybridRetriever 复用同一个 Chroma 连接
        #   - 完整链路：BM25 + 向量双路召回 → RRF 融合 → API Rerank → ScoreGuard 阈值过滤
        self.hybrid_retriever = HybridRetriever(vector_store_service=self.vector_store)

        # 兼容旧接口：保留 self.retriever 引用（指向旧的向量单路检索器），
        # 以防外部代码直接访问 self.retriever。
        # 注意：新的 retriever_docs() 已经不再使用 self.retriever 了。
        self.retriever = self.vector_store.get_retriever()

        # 步骤3：加载 RAG 专用的提示词文本（通常是一个带有 {input} 和 {context} 占位符的模板）
        self.prompt_text = load_rag_prompts()

        # 步骤4：把提示词文本转换成 LangChain 的 PromptTemplate 对象
        # PromptTemplate 会自动把占位符（如 {input}、{context}）替换成实际内容
        self.prompt_template = PromptTemplate.from_template(self.prompt_text)

        # 步骤5：绑定全局单例的聊天模型（在 factory.py 中创建好的）
        self.model = chat_model

        # 步骤6：初始化 LCEL 调用链（LangChain Expression Language）
        # chain = 提示词模板 | 模型 | 字符串输出解析器
        # 执行顺序：先填模板 → 再送模型 → 最后把模型输出解析成字符串
        self.chain = self._init_chain()

    def _init_chain(self):
        """
        初始化 LCEL 调用链（内部方法，以下划线开头表示仅供类内部使用）

        LCEL 链式语法说明（| 是管道操作符，类似 Linux 的 shell 管道）：
            self.prompt_template  ——  接收字典输入（含 input 和 context），输出填充好的提示词
            | self.model          ——  接收提示词，输出模型的生成结果（AIMessage 对象）
            | StrOutputParser()   ——  接收 AIMessage，提取其中的文本内容，输出纯字符串

        返回:
            Runnable: 一个可调用的 LangChain 链对象，使用 chain.invoke(字典) 即可执行
        """
        return self.prompt_template | self.model | StrOutputParser()

    def retriever_docs(self, query: str) -> list[Document]:
        """
        检索与用户问题最相关的参考资料（已切换为 Hybrid Recall + Rerank 完整链路）。

        新链路（计划书推荐架构）：
            1. 双路召回：
                - BM25 关键词倒排召回（按 retrieval.bm25_top_k 扩大粗召回池）
                - Chroma 向量语义召回（按 retrieval.vector_top_k 扩大粗召回池）
            2. CandidateFusion：
                - 按 chunk_id / document_id+chunk_index 做去重
                - 用 RRF（倒数排名融合）打综合分，截取 fusion_top_k 条
            3. ApiReranker：
                - 送 query + candidate 到 Rerank API，获得 query-document 相关性分数
                - 按 rerank_score 降序重排（失败时按 fail_open 兜底回退 RRF 顺序）
            4. ScoreGuard：
                - 过滤 rerank_score < min_score 的弱相关候选
                - 若过滤后为空：
                    * strategy=empty_safe   → 返回空（让 LLM 明确说资料不足，避免污染上下文）
                    * strategy=fallback_rrf → 回退 RRF 前 N 条，打低置信标记
                - 最后再裁剪到 final_top_k 条

        参数:
            query (str): 用户的问题字符串，例如 "上海迪士尼必玩项目有哪些？"

        返回:
            list[Document]: 最终入选的参考资料列表，已经按相关性从高到低排好序。
                每条 Document 的 metadata 中会额外携带：
                    - _retrieval_source / _retrieval_rank / _retrieval_score
                    - _fusion_score   （RRF 融合分）
                    - _rerank_score   （API Rerank 相关性分）
                    - _score_guard_fallback / _score_guard_reason
                便于调试日志和后续 ExplainPanel 做可解释性展示。
        """
        # 调用 HybridRetriever 的便捷接口，返回的直接就是 list[Document]
        return self.hybrid_retriever.retrieve_documents(query)

    def rag_summarize(self, query: str) -> str:
        """
        执行完整的 RAG 问答流程（对外暴露的核心方法）

        处理步骤：
            1. 根据 query 从向量库中检索相关文档
            2. 按照 token 预算把参考资料拼接成上下文（超出预算就停止追加）
            3. 把 query 和参考资料一起传给 LCEL 链，让模型生成总结回答
            4. 返回模型生成的纯文本答案

        新增的预算保护逻辑：
            不再把所有检索到的文档都无脑拼进去，而是先从配置中读取
            rag.max_context_tokens（默认 12000 tokens），然后按相似度从高到低
            依次追加参考资料，一旦超过预算立即停止，避免挤占 LLM 上下文窗口。

        兼容旧配置：
            如果配置文件中没有 rag.max_context_tokens 字段，
            则回退到「不限制」的原有逻辑（把所有文档拼进去）。

        参数:
            query (str): 用户的问题

        返回:
            str: 大模型基于参考资料生成的总结回答（纯文本）
        """

        # 步骤1：调用检索方法，获取与问题最相关的参考文档列表
        context_docs = self.retriever_docs(query)

        # 步骤2：按照 token 预算拼接参考资料（新增的预算保护逻辑）
        # 从 rag_conf 中读取 RAG 配置，优先使用新结构 rag.max_context_tokens
        rag_config = rag_conf.get("rag", {})
        max_context_tokens = rag_config.get("max_context_tokens")

        # 情况A：配置了 max_context_tokens → 使用预算模块裁剪
        if max_context_tokens is not None and max_context_tokens > 0:
            context, used_tokens, included_count = build_context_with_budget(
                docs=context_docs,
                max_context_tokens=max_context_tokens,
            )
            # 打印日志，便于调试（检索到几条、实际纳入几条、用了多少 token）
            logger.info(
                f"[RAG预算] 检索到 {len(context_docs)} 条资料，"
                f"实际纳入 {included_count} 条，"
                f"估算占用 {used_tokens}/{max_context_tokens} tokens"
            )
        # 情况B：没配置 max_context_tokens → 回退到旧逻辑（全部拼接，保持向后兼容）
        else:
            context = ""
            counter = 0
            for doc in context_docs:
                counter += 1
                context += f"【参考资料{counter}】: 参考资料：{doc.page_content} | 参考元数据：{doc.metadata}\n"

        # 步骤3：调用 LCEL 链，传入「用户问题」和「拼接好的参考资料」
        # chain.invoke() 接收一个字典，key 要和 PromptTemplate 中的占位符一一对应
        #   - "input":   对应用户的原始问题（模板中的 {input}）
        #   - "context": 对应拼接好的参考资料文本（模板中的 {context}）
        return self.chain.invoke(
            {
                "input": query,
                "context": context,
            }
        )


# 下面的代码只有在「直接运行本文件」时才会执行（用于调试和测试）
# 如果是被其他文件 import，则不会执行
if __name__ == '__main__':
    # 创建 RAG 服务实例（会自动完成所有初始化工作）
    rag = RagSummarizeService()

    # 测试：调用核心方法，询问一个问题，打印模型的回答
    print(rag.rag_summarize("小户型适合哪些扫地机器人"))
