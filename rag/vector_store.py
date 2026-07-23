"""
向量存储服务模块（Vector Store Service Module）

本模块封装了 Chroma 向量数据库的完整操作流程，负责把本地文档（PDF、TXT 等）
转换成向量并存入向量库，以及后续的向量相似度检索。

主要功能：
    1. Chroma 向量库初始化（连接本地持久化存储目录）
    2. 文档加载与去重（使用 MD5 校验，避免重复处理同一个文件）
    3. 文本分片（RecursiveCharacterTextSplitter，把长文档切成多个小块）
    4. 分批添加向量（DashScope API 单次最多处理 10 条，必须分批调用）
    5. 获取检索器（配置检索条数 k，用于后续的相似度搜索）

什么是向量库？
    向量库是专门存储「高维向量」的数据库，可以快速找到与查询向量最相似的前 k 条数据。
    类比理解：普通数据库存文字，用 LIKE 做模糊匹配；向量库存向量，用余弦相似度做语义匹配。
"""

from langchain_chroma import Chroma
from langchain_core.documents import Document
from utils.config_handler import chroma_conf

from model.factory import embed_model

from langchain_text_splitters import RecursiveCharacterTextSplitter
from utils.path_tool import get_abs_path
from utils.file_handler import pdf_loader, txt_loader, listdir_with_allowed_type, get_file_md5_hex
from utils.logger_handler import logger

import os


class VectorStoreService:
    """
    向量存储服务类

    封装了 Chroma 向量库的所有操作：初始化、文档加载、文本分片、向量入库、获取检索器。

    典型使用流程：
        vs = VectorStoreService()       # 初始化（连接向量库、创建分片器）
        vs.load_document()              # 扫描数据文件夹，把新文档转成向量入库
        retriever = vs.get_retriever()  # 获取检索器
        docs = retriever.invoke("旅游")  # 用检索器搜索相关文档
    """

    def __init__(self):
        """
        初始化方法（构造函数）

        完成两项核心初始化工作：
            1. 初始化 Chroma 向量库实例（连接本地磁盘的持久化目录）
            2. 初始化文本分片器（用于后续把长文档切成小块）
        """
        # 初始化 Chroma 向量库
        # Chroma 是一个轻量级的本地向量数据库，数据会持久化保存到磁盘指定目录
        self.vector_store = Chroma(
            collection_name=chroma_conf["collection_name"],  # 集合名称（类比数据库中的「表名」）
            embedding_function=embed_model,                  # 嵌入模型（负责把文本转成向量）
            persist_directory=chroma_conf["persist_directory"],  # 数据在磁盘上的存储路径
        )

        # 初始化递归字符文本分片器
        # 为什么要分片？因为：
        #   1. 嵌入模型对输入长度有限制（单次不能太长）
        #   2. 检索时粒度越小越精准（搜一整本书不如搜书中的某一段）
        # RecursiveCharacterTextSplitter 的特点：
        #   会按照分隔符列表（separators）优先按「段落、换行、句子、单词」的顺序递归切分，
        #   尽量保证语义的完整性，而不是生硬地按固定字符数截断
        self.spliter = RecursiveCharacterTextSplitter(
            chunk_size=chroma_conf["chunk_size"],        # 每个分片的最大字符数（从配置读取）
            chunk_overlap=chroma_conf["chunk_overlap"],  # 相邻分片之间的重叠字符数（避免上下文被切断）
            separators=chroma_conf["separators"],        # 分隔符优先级列表（先按段落切，不行再按换行切...）
            length_function=len,                          # 用于计算长度的函数（这里用 Python 内置的 len，按字符数计）
        )

    def get_retriever(self):
        """
        获取向量检索器对象

        检索器（Retriever）是 LangChain 对「向量搜索」的封装，
        外部代码只需要调用 retriever.invoke(query) 就能拿到最相似的文档，
        而不需要关心底层是怎么计算向量相似度的。

        关键参数说明：
            search_kwargs={"k": N}  ——  表示每次检索返回「最相似的前 N 条文档」
            k 太小：参考资料不足，回答可能不准
            k 太大：无关资料太多，可能把模型带偏，还会浪费 Token
            一般经验值：k=3~10，具体需要根据实际效果调优

        返回:
            VectorStoreRetriever: LangChain 的向量检索器对象，可直接 invoke(query) 使用
        """
        # as_retriever() 会把 Chroma 向量库包装成一个标准的 Retriever 对象
        # search_kwargs 中的 k 决定了每次检索返回的文档条数
        return self.vector_store.as_retriever(search_kwargs={"k": chroma_conf["k"]})

    def load_document(self):
        """
        从数据文件夹中扫描并加载文档，转换为向量后存入 Chroma 向量库（对外的核心方法）

        完整处理流程：
            1. 扫描数据目录，获取所有允许类型（PDF、TXT）的文件路径
            2. 对每个文件计算 MD5 哈希值，检查是否已经处理过（去重逻辑）
            3. 如果是新文件 → 根据后缀选择对应的加载器（PDF 或 TXT）读取内容
            4. 用文本分片器把长文档切成多个小块（chunk）
            5. 分批调用 add_documents（DashScope API 单次最多 10 条），把分片转成向量入库
            6. 处理成功后，把该文件的 MD5 写入记录文件，下次运行时跳过

        什么是 MD5 去重？
            MD5 是一种哈希算法，可以把任意文件的内容转换成一个固定长度（32位）的唯一字符串。
            如果两个文件的 MD5 相同，就说明它们的内容完全一致（哪怕文件名不同）。
            这样可以避免同一个文件被反复加载到向量库中，造成数据冗余和检索结果重复。

        返回:
            None: 无返回值，结果通过日志输出
        """

        # -------------- 内部辅助函数 1：检查某个 MD5 是否已经处理过 --------------
        def check_md5_hex(md5_for_check: str):
            """
            检查指定的 MD5 哈希值是否已经存在于记录文件中

            原理：维护一个纯文本文件，每行存一个已处理文件的 MD5 值。
                  每次加载新文件前，先打开这个文件逐行比对，如果有相同的就说明已经处理过。

            参数:
                md5_for_check (str): 待检查的 MD5 哈希字符串（32 位十六进制）

            返回:
                bool: True = 该 MD5 已存在（文件已经处理过，应当跳过）
                      False = 该 MD5 不存在（是新文件，需要处理）
            """
            # 先判断 MD5 记录文件是否存在
            if not os.path.exists(get_abs_path(chroma_conf["md5_hex_store"])):
                # 记录文件不存在 → 说明是第一次运行，创建一个空文件
                open(get_abs_path(chroma_conf["md5_hex_store"]), "w", encoding="utf-8").close()
                return False            # 文件刚创建，肯定没处理过，返回 False

            # 记录文件已存在 → 以只读方式打开，逐行读取比对
            with open(get_abs_path(chroma_conf["md5_hex_store"]), "r", encoding="utf-8") as f:
                # readlines() 把文件所有行读成一个列表
                for line in f.readlines():
                    # strip() 去掉行首尾的空白字符（换行符 \n、空格、制表符等）
                    line = line.strip()
                    # 找到完全匹配的 MD5 → 说明已经处理过
                    if line == md5_for_check:
                        return True     # 返回 True，外层逻辑会跳过这个文件

                # 遍历完所有行都没找到匹配的 → 说明是新文件
                return False            # 返回 False，外层逻辑会处理这个文件

        # -------------- 内部辅助函数 2：把新处理的 MD5 追加写入记录文件 --------------
        def save_md5_hex(md5_for_check: str):
            """
            将处理成功的文件 MD5 追加写入记录文件

            使用 "a"（append 追加）模式打开文件，每次在文件末尾写入新的一行。
            处理成功后一定要调用本方法，否则下次运行还会重复加载同一个文件。

            参数:
                md5_for_check (str): 处理成功的文件 MD5 哈希字符串

            返回:
                None: 无返回值
            """
            # "a" = append 追加模式，会在文件末尾写入而不是覆盖
            with open(get_abs_path(chroma_conf["md5_hex_store"]), "a", encoding="utf-8") as f:
                f.write(md5_for_check + "\n")  # 写入 MD5 + 换行符（下次读取时逐行拆分）

        # -------------- 内部辅助函数 3：根据文件后缀选择加载器读取文档内容 --------------
        def get_file_documents(read_path: str):
            """
            根据文件的后缀名，选择对应的加载器读取文件内容，返回 LangChain Document 列表

            参数:
                read_path (str): 文件的绝对路径

            返回:
                list[Document]: 读取到的文档列表
                    （PDF 可能会返回多页 → 多个 Document；TXT 通常返回 1 个 Document）
                    如果文件类型不支持，返回空列表 []
            """
            # 后缀是 .txt → 用 TXT 加载器
            if read_path.endswith("txt"):
                return txt_loader(read_path)

            # 后缀是 .pdf → 用 PDF 加载器
            if read_path.endswith("pdf"):
                return pdf_loader(read_path)

            # 其他类型 → 暂不支持，返回空列表
            return []

        # -------------- 主流程开始 --------------

        # 步骤1：扫描数据目录，获取所有允许类型（.pdf、.txt）的文件路径列表
        # listdir_with_allowed_type 会递归遍历目录下的所有文件，只保留后缀在 allow_knowledge_file_type 中的
        allowed_files_path: list[str] = listdir_with_allowed_type(
            get_abs_path(chroma_conf["data_path"]),          # 数据目录的绝对路径
            tuple(chroma_conf["allow_knowledge_file_type"]),  # 允许的文件后缀（元组形式，如 (".pdf", ".txt")）
        )

        # 步骤2：逐个处理每个文件
        for path in allowed_files_path:
            # 计算当前文件的 MD5 哈希值（文件内容的唯一指纹）
            md5_hex = get_file_md5_hex(path)

            # 用 MD5 检查：这个文件之前是否已经成功加载到向量库？
            if check_md5_hex(md5_hex):
                # 已处理过 → 写日志并跳过，避免重复入库
                logger.info(f"[加载知识库]{path}内容已经存在知识库内，跳过")
                continue

            # 用 try-except 包裹单个文件的处理逻辑，确保某个文件报错不会影响后续文件
            try:
                # 步骤3：根据文件后缀，调用对应的加载器读取文件内容
                documents: list[Document] = get_file_documents(path)

                # 如果读取结果为空（文件损坏或内容为空）→ 跳过
                if not documents:
                    logger.warning(f"[加载知识库]{path}内没有有效文本内容，跳过")
                    continue

                # 步骤4：调用文本分片器，把读出来的长文档切成多个小分片（chunk）
                # 例如：一篇 10000 字的文章 → 切成 10 个 1000 字的分片
                split_document: list[Document] = self.spliter.split_documents(documents)

                # 如果分片后结果为空（极端情况）→ 跳过
                if not split_document:
                    logger.warning(f"[加载知识库]{path}分片后没有有效文本内容，跳过")
                    continue

                # 步骤5：分批把分片添加到向量库
                # 为什么要分批？因为 DashScope 的 Embedding API 单次请求最多处理 10 条文本
                # 如果一次传 50 条，API 会直接报错，所以必须每 10 条调用一次 add_documents
                batch_size = 10  # 每批最多 10 条（和 DashScope API 限制保持一致）
                # range(起始位置, 结束位置, 步长) → 产生 0, 10, 20, 30, ... 这样的索引
                for i in range(0, len(split_document), batch_size):
                    # 切片操作：split_document[i:i+batch_size] 取出当前批次的 10 条（最后一批可能不足 10 条）
                    # add_documents 会：① 调用嵌入模型把文本转成向量 ② 把向量和文本存入 Chroma
                    self.vector_store.add_documents(split_document[i:i + batch_size])

                # 步骤6：文件处理成功 → 把它的 MD5 写入记录文件，下次运行跳过
                # 注意：一定要在全部处理成功之后再写 MD5！
                # 如果中途报错还没执行到这里，下次运行会重新处理这个文件
                save_md5_hex(md5_hex)

                # 写日志：加载成功
                logger.info(f"[加载知识库]{path} 内容加载成功")
            except Exception as e:
                # 捕获所有异常，确保单个文件加载失败不会中断整个流程
                # exc_info=True 会把完整的异常堆栈信息（报错位置、调用链）一起写入日志，便于排查问题
                logger.error(f"[加载知识库]{path}加载失败：{str(e)}", exc_info=True)
                # 跳过当前文件，继续处理下一个
                continue


# 下面的代码只有在「直接运行本文件」时才会执行（用于调试和测试）
if __name__ == '__main__':
    # 创建向量存储服务实例（会自动初始化 Chroma 和分片器）
    vs = VectorStoreService()

    # 扫描数据文件夹，把新文档加载到向量库（MD5 去重）
    vs.load_document()

    # 获取检索器（每次返回前 k 条最相似的文档）
    retriever = vs.get_retriever()

    # 测试：用关键词「旅游」做一次向量相似度检索
    res = retriever.invoke("旅游")
    # 遍历打印检索结果的内容
    for r in res:
        print(r.page_content)  # 打印文档的实际文本内容
        print("-" * 20)        # 打印分隔线，便于区分不同的文档
