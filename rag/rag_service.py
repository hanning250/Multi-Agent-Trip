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

from rag.vector_store import VectorStoreService
from utils.prompt_loader import load_rag_prompts
from langchain_core.prompts import PromptTemplate
from model.factory import chat_model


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
            1. 初始化向量存储服务（用于从 Chroma 中检索资料）
            2. 创建检索器 retriever（封装了检索逻辑的对象）
            3. 加载并创建提示词模板（告诉模型该如何回答）
            4. 绑定聊天模型（大语言模型，负责生成回答）
            5. 初始化 LCEL 调用链（把以上组件串起来）
        """
        # 步骤1：初始化向量存储服务（连接到 Chroma 向量数据库）
        self.vector_store = VectorStoreService()

        # 步骤2：从向量存储服务获取检索器对象
        # 检索器的作用：给定一个查询字符串，返回最相似的 k 条文档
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
        从向量数据库中检索与用户问题最相关的参考资料

        原理简述：
            1. 先把用户的 query 通过嵌入模型转成向量
            2. 在 Chroma 向量库中做向量相似度搜索
            3. 返回最相似的前 k 条文档（k 的值在 vector_store.py 的 get_retriever 中配置）

        参数:
            query (str): 用户的问题字符串，例如 "小户型适合哪些扫地机器人？"

        返回:
            list[Document]: 检索到的文档列表
                Document 是 LangChain 的内置类，主要包含两个属性：
                    - page_content (str): 文档的实际文本内容
                    - metadata (dict):     文档的元数据（例如来源文件名、页码等）
        """
        # invoke = 触发 / 调用，传入查询字符串，返回检索结果
        return self.retriever.invoke(query)

    def rag_summarize(self, query: str) -> str:
        """
        执行完整的 RAG 问答流程（对外暴露的核心方法）

        处理步骤：
            1. 根据 query 从向量库中检索相关文档
            2. 把所有文档的内容和元数据拼接成一段带序号的参考资料文本
            3. 把 query 和参考资料一起传给 LCEL 链，让模型生成总结回答
            4. 返回模型生成的纯文本答案

        参数:
            query (str): 用户的问题

        返回:
            str: 大模型基于参考资料生成的总结回答（纯文本）
        """

        # 步骤1：调用检索方法，获取与问题最相关的参考文档列表
        context_docs = self.retriever_docs(query)

        # 步骤2：把所有参考文档拼接成一段格式化的文本
        # 初始化空字符串，用于逐步拼接所有参考资料
        context = ""
        # 计数器，给每条参考资料编序号（参考资料1、参考资料2、...）
        counter = 0
        # 遍历每一篇检索到的文档
        for doc in context_docs:
            counter += 1  # 序号自增
            # 拼接格式示例：
            # 【参考资料1】: 参考资料：小户型适合体积小、噪音低的扫地机器人... | 参考元数据：{'source': 'xxx.pdf', 'page': 3}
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
