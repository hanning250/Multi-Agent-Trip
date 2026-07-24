"""
RAG 检索候选文档类型模块（RAG Retrieval Candidate Types Module）

本模块定义了 Hybrid Recall + Rerank 链路中跨模块传递的统一数据结构。

设计动机：
    早期实现中，各模块之间直接裸传 LangChain 的 Document 对象。
    这样做的问题是：当一份候选文档经历「BM25召回 → 融合 → Rerank」多步流转后，
    我们无法回答"这份资料为什么被选进来？它的 BM25 得分是多少？Rerank 得分又是多少？"。
    因此引入统一的 RetrievalCandidate 包装类，在每一步都把对应环节的评分记录下来，
    便于后续 ExplainPanel 做可解释性展示，也方便调参时观察各阶段效果。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional

from langchain_core.documents import Document


# 候选文档来源类型
# - "vector" : 来自向量语义召回（相似度搜索）
# - "bm25"   : 来自 BM25 关键词倒排召回（精确词匹配）
# - "hybrid" : 来自两路融合后的结果（中间态或输出态）
RetrievalSource = Literal["vector", "bm25", "hybrid"]


@dataclass
class RetrievalCandidate:
    """
    RAG 检索链路中的「候选文档」包装类。

    每一条候选文档都携带原始 Document，以及它在各个处理阶段的评分与排名。
    这样设计的好处：
        1. 跨模块传递时信息不丢失，便于调试和解释。
        2. 每一步（BM25/向量召回、RRF融合、API Rerank、ScoreGuard）都可以
           在同一个对象上追加自己的处理痕迹，而不需要反复定义新数据结构。
        3. 最后可以根据 fusion_score 或 rerank_score 做排序，不再依赖隐式约定。

    典型使用方式：
        cand = RetrievalCandidate(
            doc=Document(page_content="...", metadata={"chunk_id": "..."}),
            source="vector",
            rank=1,
            score=0.87,
        )
    """

    # 原始 LangChain Document 对象（含 page_content 和 metadata）
    doc: Document

    # 来源：vector / bm25 / hybrid
    source: RetrievalSource

    # 本路召回内部的排名（1-based，第1名最相关）
    rank: int

    # 本路召回的原始相似度评分
    # - 向量召回：通常是余弦相似度或距离，范围不定
    # - BM25 召回：BM25 打分，值越大越相关
    # 如果该环节没有评分（比如纯排名信息），填 None
    score: Optional[float] = None

    # RRF 融合后的综合评分（由 fusion.py 赋值）
    # RRF 是「倒数排名融合」，值越大代表在多路召回中都排名靠前
    fusion_score: Optional[float] = None

    # API Rerank 后的 query-document 相关性评分（由 reranker.py 赋值）
    # 常用模型（如 bge-reranker-v2-m3）输出范围是 0 ~ 1，越接近 1 越相关
    rerank_score: Optional[float] = None

    def get_dedup_key(self) -> str:
        """
        生成该候选文档的去重稳定键（dedup key）。

        为什么不直接用 doc.page_content 做去重：
            1. 纯文本内容可能出现在不同 chunk 中（不同版本或不同文档），
               但它们实际是不同的知识片段，不该被去重。
            2. metadata 中的 chunk_id / document_id + chunk_index 是在入库时
               由 vector_store.py 稳定生成的，比文本哈希更可靠。

        去重优先级（按计划书建议，从高到低尝试，找到第一个可用的就用）：
            1. document_id + chunk_index   —— 最稳定：BM25 和向量召回两路 metadata 都稳定写入
            2. chunk_id                    —— 次优：新入库的 chunks 已写入 metadata，旧库需要走 BM25 侧回填
            3. source + page_content 哈希  —— 兜底，防止 metadata 缺失时崩掉

        返回:
            str: 一个可以作为字典 key 或 set 元素的去重键字符串
        """
        meta = self.doc.metadata or {}

        # 优先级1：document_id + chunk_index 组合键
        # 为什么把这个放第一位（而不是 chunk_id）：
        #   vector_store.py 入库时一定会把 document_id 和 chunk_index 写进 metadata，
        #   因此向量召回的 Document 里这两个字段是 100% 存在的；
        #   BM25Retriever 从 Chroma.get() 取回的 metadata 同样也含这两个字段。
        #   两路统一用这个组合键做 dedup，在新旧版本的知识库上都不会出现重复。
        doc_id = meta.get("document_id")
        chunk_idx = meta.get("chunk_index")
        if doc_id is not None and chunk_idx is not None:
            return f"doc:{doc_id}#chunk:{chunk_idx}"

        # 优先级2：chunk_id 字段
        # 新入库（修复 P1 后）的 chunks metadata 里也会写 chunk_id；
        # 这里保留作为兼容，极端场景下（比如某一路召回缺 metadata）可以兜底。
        chunk_id = meta.get("chunk_id")
        if chunk_id:
            return f"chunk_id:{chunk_id}"

        # 优先级3：兜底方案：来源标识 + 内容哈希
        import hashlib
        content_hash = hashlib.md5(
            (self.source + "|" + (self.doc.page_content or "")).encode("utf-8")
        ).hexdigest()
        return f"fallback:{content_hash}"

    def as_document(self) -> Document:
        """
        把候选文档还原成 LangChain 的 Document 对象（供最后一步上下文拼接使用）。

        同时会把各阶段的评分以 metadata 形式写回，方便：
            - 调试日志里看打分情况
            - ExplainPanel 做可解释性展示
        """
        # 拷贝一份 metadata，避免修改原始 Document 的引用
        enriched_meta = dict(self.doc.metadata or {})

        # 写入各阶段的评分（如果该阶段已经处理过）
        enriched_meta["_retrieval_source"] = self.source
        enriched_meta["_retrieval_rank"] = self.rank
        if self.score is not None:
            enriched_meta["_retrieval_score"] = self.score
        if self.fusion_score is not None:
            enriched_meta["_fusion_score"] = self.fusion_score
        if self.rerank_score is not None:
            enriched_meta["_rerank_score"] = self.rerank_score

        return Document(
            page_content=self.doc.page_content,
            metadata=enriched_meta,
        )
