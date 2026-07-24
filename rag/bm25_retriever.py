"""
BM25 关键词召回模块（BM25 Keyword Retriever Module）

BM25 是什么？
    BM25 是一种基于「词频-逆文档频率（TF-IDF）」思想的经典文本相关性打分算法。
    简单理解：一份文档中，与用户 query 相同的关键词出现次数越多、且这些关键词在整体语料中越"罕见"，
    这份文档与 query 的相关性得分就越高。

为什么需要 BM25（向量召回不够用吗？）：
    向量召回（Chroma 语义相似度搜索）擅长处理「语义相近但用词不同」的问题，
    比如 query="带小孩去哪玩" 能匹配到 "亲子游好去处"。
    但它对「精确关键词匹配」反而不敏感——例如地名（上海/成都）、景点名（故宫/迪士尼）、
    日期编号（国庆/春运）、政策条款编号这类关键词，语义向量未必能把"字面完全一致"
    的结果排到最前面。
    BM25 的价值就是补足这块短板：凡是 query 中出现的关键名词，在召回阶段先通过
    字面倒排抓一批候选，再和向量召回一起送融合，扩大覆盖面。

本模块职责边界（严格遵守计划书要求）：
    ✅ 只负责 BM25 的倒排索引构建、打分和 top-k 召回
    ✅ 不知道 LLM、prompt、budget 是什么
    ❌ 不做任何去重（去重交给 fusion.py）
    ❌ 不调用任何模型 API
"""

from __future__ import annotations

import threading
from typing import Any, Callable, Optional

from langchain_core.documents import Document

from rag.types import RetrievalCandidate
from rag.vector_store import VectorStoreService
from utils.config_handler import rag_conf
from utils.logger_handler import logger


def _jieba_tokenize(text: str) -> list[str]:
    """
    用 jieba 对中文文本做分词。

    为什么选 jieba 作为第一版 tokenizer：
        1. 中文友好：jieba 是中文分词领域最成熟的库，对旅行场景中的地名、景点名
           识别效果不错。
        2. 零配置：开箱即用，不需要额外下载模型或自定义词典（后续可升级为领域词典）。
        3. 对 BM25 场景够用：BM25 主要关心"词是否出现"，对分词精度容忍度较高。

    分词策略说明：
        - 先按 jieba.lcut 做标准分词（精确模式）
        - 过滤掉纯空白、纯标点、单字（单字对 BM25 贡献小且噪音大）
        - 统一小写（英文关键词匹配时大小写不敏感）
    """
    # 延迟 import：避免没有安装 jieba 时，模块加载就崩
    # （会在 BM25Retriever.__init__ 中统一检查依赖）
    import jieba  # type: ignore

    if not text:
        return []

    tokens: list[str] = []
    for raw_token in jieba.lcut(text):
        token = raw_token.strip().lower()
        # 过滤条件：非空 + 长度 ≥ 2（单字大多是停用词或切分噪音）
        if len(token) >= 2 and any(ch.isalnum() or ord(ch) > 127 for ch in token):
            tokens.append(token)
    return tokens


class BM25Retriever:
    """
    BM25 关键词召回器。

    工作流程：
        1. 初始化：从 Chroma 向量库中拉取所有已入库的 chunks，构建 BM25 倒排索引。
        2. 召回：给定 query，对 query 分词，然后用 BM25 算法给所有 chunks 打分，
                 返回得分最高的 top_k 条 RetrievalCandidate。

    关于缓存（避免每次 query 都重建索引）：
        - 知识库文件通常是「偶尔更新、高频查询」的模式。
        - 因此首次构建索引后，缓存在内存中；除非显式调用 rebuild_index()，
          否则不会重新拉取 Chroma 数据。
        - 若后续引入「知识库热更新」，可以在更新完 Chroma 后主动调用 rebuild_index()。
    """

    def __init__(
        self,
        *,
        tokenizer: Optional[Callable[[str], list[str]]] = None,
        bm25_config: Optional[dict[str, Any]] = None,
        vector_store_service: Optional[VectorStoreService] = None,
    ):
        """
        初始化 BM25 召回器。

        参数:
            tokenizer:       可选的自定义分词函数，签名为 (text: str) -> list[str]。
                             不传则默认使用 jieba 分词。
            bm25_config:     可选的 BM25 参数（k1、b 等），不传则使用 rank-bm25 默认值。
            vector_store_service: 可选的 VectorStoreService 实例，不传则内部新建一个。
        """
        # 步骤1：读取 YAML 中的 bm25 配置（用户可配置是否启用、使用哪个 tokenizer）
        bm25_yaml_cfg = rag_conf.get("bm25", {}) or {}
        self._enabled: bool = bool(bm25_yaml_cfg.get("enabled", True))
        tokenizer_name = str(bm25_yaml_cfg.get("tokenizer", "jieba")).lower()

        # 步骤2：绑定分词函数（自定义优先，其次按配置名选择）
        if tokenizer is not None:
            self._tokenize = tokenizer
        elif tokenizer_name == "jieba":
            # 验证 jieba 依赖已安装
            self._ensure_dependency("jieba")
            self._tokenize = _jieba_tokenize
        else:
            # 未知 tokenizer 名 → 兜底用 jieba，不抛错（降级策略）
            logger.warning(f"[BM25] 未知 tokenizer 名称: {tokenizer_name}，回退到 jieba")
            self._ensure_dependency("jieba")
            self._tokenize = _jieba_tokenize

        # 步骤3：验证 rank-bm25 依赖已安装
        self._ensure_dependency("rank_bm25", pip_name="rank-bm25")

        # 步骤4：保存 BM25 自定义参数（k1、b）
        self._bm25_extra_params: dict[str, Any] = dict(bm25_config or {})

        # 步骤5：保存向量存储服务引用（或内部新建）
        self._vector_store = vector_store_service or VectorStoreService()

        # 步骤6：内部缓存状态（懒加载，首次调用 retrieve 时才真正构建索引）
        # 用线程锁保证多线程场景下（FastAPI 多 worker / 多请求）构建索引是线程安全的
        self._lock = threading.Lock()
        self._corpus: list[Document] = []          # 所有 chunk 的 Document 列表（按序）
        self._tokenized_corpus: list[list[str]] = []  # 对应分词后的二维列表
        self._bm25_index: Any = None               # rank_bm25.BM25Okapi 实例
        self._index_built = False                  # 是否已构建完成（防止重复构建）

    # ------------------------------------------------------------------
    # 依赖检查
    # ------------------------------------------------------------------
    @staticmethod
    def _ensure_dependency(module_name: str, pip_name: Optional[str] = None) -> None:
        """
        检查某个可选依赖是否已经安装。

        如果未安装：
            - 不会直接抛异常让整个程序启动失败（fail-soft）
            - 而是在日志里给出 pip install 提示，BM25Retriever.retrieve() 在运行时
              会返回空列表，让 hybrid 链路自动降级为「纯向量召回」。

        参数:
            module_name: import 时使用的模块名（如 jieba、rank_bm25）
            pip_name:    pip install 时使用的包名（如 rank-bm25），
                         不传则默认等于 module_name
        """
        import importlib
        try:
            importlib.import_module(module_name)
        except ImportError:
            display = pip_name or module_name
            logger.warning(
                f"[BM25] 缺少可选依赖 `{display}`，BM25 召回将被禁用。\n"
                f"       请运行: pip install {display}"
            )

    # ------------------------------------------------------------------
    # 索引构建
    # ------------------------------------------------------------------
    def _build_index_if_needed(self) -> None:
        """
        懒加载构建 BM25 索引（线程安全）。

        为什么不放在 __init__ 里直接构建：
            1. 启动加速：模块导入 / 服务初始化时不做重活，首次查询才真正加载。
            2. 避免 Chroma 还没 load_document() 就提前建了一个空索引。
        """
        # 双重检查锁（Double-Checked Locking）
        if self._index_built:
            return
        with self._lock:
            if self._index_built:
                return

            if not self._enabled:
                logger.info("[BM25] 配置中 bm25.enabled=false，跳过 BM25 索引构建")
                self._index_built = True
                return

            try:
                # 步骤1：从 Chroma 中拉取所有已入库的 chunks
                # vector_store.get() 返回形如 {ids, documents, metadatas, embeddings} 的字典
                raw = self._vector_store.vector_store.get(
                    include=["documents", "metadatas"]
                )
                ids: list[str] = raw.get("ids") or []
                docs_text: list[str] = raw.get("documents") or []
                metas_list: list[dict] = raw.get("metadatas") or []

                chunk_count = len(ids)
                logger.info(f"[BM25] 从 Chroma 拉取到 {chunk_count} 条 chunks，开始构建 BM25 索引")

                if chunk_count == 0:
                    logger.warning("[BM25] Chroma 知识库为空，BM25 索引将是空壳（返回空结果）")
                    self._corpus = []
                    self._tokenized_corpus = []
                    self._bm25_index = None
                    self._index_built = True
                    return

                # 步骤2：把原始数据组装回 LangChain Document 对象
                corpus: list[Document] = []
                for i in range(chunk_count):
                    meta = dict(metas_list[i] or {})
                    # 确保 chunk_id 存在（Chroma 的 ids 对应 vector_store 写入时的 chunk_id）
                    if "chunk_id" not in meta and i < len(ids):
                        meta["chunk_id"] = ids[i]
                    corpus.append(
                        Document(
                            page_content=docs_text[i] if i < len(docs_text) else "",
                            metadata=meta,
                        )
                    )

                # 步骤3：对每个 chunk 的文本做分词
                tokenized_corpus: list[list[str]] = []
                for doc in corpus:
                    tokens = self._tokenize(doc.page_content or "")
                    tokenized_corpus.append(tokens)

                # 步骤4：用 rank_bm25 构建 BM25Okapi 索引
                # BM25Okapi 是 BM25 算法家族中最常用的实现
                from rank_bm25 import BM25Okapi  # type: ignore
                bm25_index = BM25Okapi(tokenized_corpus, **self._bm25_extra_params)

                # 步骤5：把结果写入实例字段（最后一步才更新，保证构建失败不污染缓存）
                self._corpus = corpus
                self._tokenized_corpus = tokenized_corpus
                self._bm25_index = bm25_index
                self._index_built = True
                logger.info(f"[BM25] 索引构建完成，共 {chunk_count} 条 chunks")

            except Exception as exc:
                # 构建失败：打日志，但不抛异常让程序启动不了
                # 这样 retrieve() 会因为 _index_built=False 在下一次尝试重入构建
                logger.error(f"[BM25] 索引构建失败：{exc}", exc_info=True)

    def rebuild_index(self) -> None:
        """
        强制重建 BM25 索引（知识库内容更新后调用）。

        典型场景：
            - 调用了 vector_store.load_document() 新增/更新了知识库文件
            - 切换了 tokenizer
        """
        with self._lock:
            self._corpus = []
            self._tokenized_corpus = []
            self._bm25_index = None
            self._index_built = False
        logger.info("[BM25] 已清空索引缓存，下次 retrieve 时将重新构建")

    # ------------------------------------------------------------------
    # 核心检索接口
    # ------------------------------------------------------------------
    def retrieve(self, query: str, top_k: int) -> list[RetrievalCandidate]:
        """
        执行 BM25 关键词召回。

        处理步骤：
            1. （懒加载）如果索引还没构建，先构建
            2. 对 query 做分词
            3. 用 BM25 给语料中所有 chunk 打分
            4. 取得分最高的 top_k 条，封装成 RetrievalCandidate 返回

        参数:
            query (str): 用户的查询问题
            top_k (int): 召回数量上限（返回结果 ≤ top_k）

        返回:
            list[RetrievalCandidate]: BM25 召回结果，按相关性从高到低排序。
                每条 candidate 的 source="bm25"、score=BM25 原始得分、rank 从 1 开始。
        """
        # 防御性编程：top_k 非法值直接返回空
        if top_k is None or top_k <= 0:
            return []

        # （懒加载）确保索引已构建
        self._build_index_if_needed()

        # 未启用或构建失败 → 返回空（让 hybrid 链路降级为纯向量）
        if not self._enabled or self._bm25_index is None or not self._corpus:
            return []

        try:
            # 步骤1：对 query 做分词
            query_tokens = self._tokenize(query or "")
            if not query_tokens:
                # query 全是停用词或空 → 返回空候选，不污染后续融合
                return []

            # 步骤2：BM25 打分（返回与语料同长度的 numpy 数组，第 i 个元素对应第 i 条 chunk 的分数）
            # get_scores() 在 rank-bm25 0.2.x 中返回 numpy.ndarray
            scores = self._bm25_index.get_scores(query_tokens)

            # 步骤3：把 (索引, 得分) 组合成元组列表，然后按得分降序排列
            # Python 内置 sorted 对小批量（几千条）性能够用，没必要上 numpy argsort
            indexed_scores: list[tuple[int, float]] = [
                (i, float(scores[i])) for i in range(len(scores))
            ]
            indexed_scores.sort(key=lambda x: x[1], reverse=True)

            # 步骤4：取 top_k 条，且过滤掉得分为 0 的项（完全不匹配）
            candidates: list[RetrievalCandidate] = []
            rank = 0
            for idx, bm25_score in indexed_scores:
                # 得分为 0 或负数的都是完全不相关的，直接停止（因为已排序，后面的也都是 0）
                if bm25_score <= 0:
                    break
                rank += 1
                if rank > top_k:
                    break
                candidates.append(
                    RetrievalCandidate(
                        doc=self._corpus[idx],
                        source="bm25",
                        rank=rank,
                        score=bm25_score,
                    )
                )

            logger.debug(
                f"[BM25] query='{query[:50]}...' 分词={query_tokens}，召回 {len(candidates)}/{top_k} 条"
            )
            return candidates

        except Exception as exc:
            # 召回过程出错 → 打日志 + 返回空（不影响 RAG 主链路，主链路会自动降级）
            logger.error(f"[BM25] 召回异常：query='{query[:80]}...' 错误={exc}", exc_info=True)
            return []
