"""混合检索编排器模块。"""

from __future__ import annotations

from typing import Optional

from langchain_core.documents import Document

from rag.bm25_retriever import BM25Retriever
from rag.fusion import CandidateFusion
from rag.reranker import HttpRerankerClient, BaseRerankerClient
from rag.score_guard import ScoreGuard, ScoreGuardResult
from rag.types import RetrievalCandidate
from rag.vector_store import VectorStoreService
from utils.config_handler import rag_conf
from utils.logger_handler import logger


def _resolve_retrieval_config() -> dict:
    """从 rag_conf 中解析 retrieval 级配置。"""
    retrieval_cfg = rag_conf.get("retrieval", {}) or {}

    mode = str(retrieval_cfg.get("mode", "hybrid")).lower()
    allowed_modes = ("hybrid", "vector", "bm25")
    if mode not in allowed_modes:
        logger.warning(
            f"[HybridRetriever] 未知 retrieval.mode={mode}，已回退到 hybrid"
        )
        mode = "hybrid"

    vector_top_k = int(retrieval_cfg.get("vector_top_k", 20))
    bm25_top_k = int(retrieval_cfg.get("bm25_top_k", 20))

    if vector_top_k < 1:
        vector_top_k = 20
    if bm25_top_k < 1:
        bm25_top_k = 20

    return {
        "mode": mode,
        "vector_top_k": vector_top_k,
        "bm25_top_k": bm25_top_k,
    }


class HybridRetriever:
    """混合检索编排器。"""

    def __init__(
        self,
        *,
        vector_store_service: Optional[VectorStoreService] = None,
        bm25_retriever: Optional[BM25Retriever] = None,
        fusion: Optional[CandidateFusion] = None,
        reranker: Optional[BaseRerankerClient] = None,
        score_guard: Optional[ScoreGuard] = None,
    ):
        """初始化 HybridRetriever。"""
        self._retrieval_cfg = _resolve_retrieval_config()
        self.mode: str = self._retrieval_cfg["mode"]
        self.vector_top_k: int = self._retrieval_cfg["vector_top_k"]
        self.bm25_top_k: int = self._retrieval_cfg["bm25_top_k"]

        self.vector_store = vector_store_service or VectorStoreService()
        self.bm25 = bm25_retriever or BM25Retriever(vector_store_service=self.vector_store)
        self.fusion = fusion or CandidateFusion()
        self.reranker: BaseRerankerClient = reranker or HttpRerankerClient()
        self.score_guard = score_guard or ScoreGuard()

        logger.info(
            f"[HybridRetriever] 初始化完成：mode={self.mode}，"
            f"vector_top_k={self.vector_top_k}，bm25_top_k={self.bm25_top_k}"
        )

    def _vector_retrieve(self, query: str) -> list[RetrievalCandidate]:
        """调用 Chroma 向量相似度搜索，并包装成 RetrievalCandidate 列表。"""
        if self.mode not in ("hybrid", "vector"):
            return []

        try:
            raw_docs = self.vector_store.vector_store.similarity_search(
                query=query,
                k=self.vector_top_k,
            )
        except Exception as exc:
            logger.error(
                f"[HybridRetriever] 向量召回异常：query='{query[:80]}...' 错误={exc}",
                exc_info=True,
            )
            return []

        candidates: list[RetrievalCandidate] = []
        for idx, doc in enumerate(raw_docs):
            rank = idx + 1
            candidates.append(
                RetrievalCandidate(
                    doc=doc,
                    source="vector",
                    rank=rank,
                    score=None,
                )
            )

        logger.debug(
            f"[HybridRetriever] 向量召回完成：query='{query[:50]}...' → {len(candidates)}/{self.vector_top_k} 条"
        )
        return candidates

    def _bm25_retrieve(self, query: str) -> list[RetrievalCandidate]:
        """调用 BM25Retriever 做关键词召回，外包一层异常防御。"""
        if self.mode not in ("hybrid", "bm25"):
            return []
        try:
            result = self.bm25.retrieve(query, top_k=self.bm25_top_k)
        except Exception as exc:
            logger.error(
                f"[HybridRetriever] BM25 召回异常：query='{query[:80]}...' 错误={exc}",
                exc_info=True,
            )
            return []
        return result

    def retrieve(self, query: str) -> tuple[list[RetrievalCandidate], ScoreGuardResult]:
        """执行完整的 Hybrid Recall + Rerank 链路。"""
        if not query or not query.strip():
            empty_result = ScoreGuardResult(
                candidates=[],
                filtered_count=0,
                used_fallback=False,
                fallback_reason="query 为空",
            )
            return [], empty_result

        vector_cands = self._vector_retrieve(query)
        bm25_cands = self._bm25_retrieve(query)

        logger.info(
            f"[HybridRetriever] 步骤1-双路召回："
            f"向量 {len(vector_cands)} 条，BM25 {len(bm25_cands)} 条"
        )

        if self.mode == "vector":
            fused = vector_cands
            for idx, c in enumerate(fused):
                if c.fusion_score is None:
                    c.fusion_score = 1.0 / (60 + idx + 1)
        elif self.mode == "bm25":
            fused = bm25_cands
            for idx, c in enumerate(fused):
                if c.fusion_score is None:
                    c.fusion_score = 1.0 / (60 + idx + 1)
        else:
            fused = self.fusion.merge(
                bm25_candidates=bm25_cands,
                vector_candidates=vector_cands,
            )

        if not fused:
            empty_guard = ScoreGuardResult(
                candidates=[],
                filtered_count=0,
                used_fallback=False,
                fallback_reason="两路召回 + 融合后没有候选（知识库可能为空）",
            )
            return [], empty_guard

        reranker_fail_open: bool = bool(getattr(self.reranker, "fail_open", True))
        try:
            reranked = self.reranker.rerank(query, fused)
        except Exception as exc:
            if reranker_fail_open:
                logger.error(
                    f"[HybridRetriever] Rerank 阶段异常（fail_open=true → 回退 RRF 顺序）：{exc}",
                    exc_info=True,
                )
                reranked = fused
            else:
                logger.error(
                    f"[HybridRetriever] Rerank 阶段异常（fail_open=false → 继续抛出，不兜底）：{exc}",
                    exc_info=True,
                )
                raise

        logger.info(
            f"[HybridRetriever] 步骤3-Rerank："
            f"输入 {len(fused)} 条，输出 {len(reranked)} 条"
        )

        guard_result: ScoreGuardResult = self.score_guard.filter(reranked)

        logger.info(
            f"[HybridRetriever] 全链路完成："
            f"最终输出 {len(guard_result.candidates)} 条候选；{guard_result.to_log_line()}"
        )
        return guard_result.candidates, guard_result

    def retrieve_documents(self, query: str) -> list[Document]:
        """对外暴露的最终接口，直接返回 LangChain Document。"""
        final_candidates, _ = self.retrieve(query)
        return [c.as_document() for c in final_candidates]
