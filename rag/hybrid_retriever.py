"""
混合检索编排器模块（Hybrid Retriever Orchestrator Module）

本模块是整个 Hybrid Recall + Rerank 链路的「总指挥」。
它本身不做任何算法，只负责把以下组件按正确顺序调用起来：

    用户 query
        ↓
    [BM25Retriever]  ← 关键词倒排召回 → bm25_candidates
    [VectorRetriever] ← 向量语义召回 → vector_candidates
        ↓
    [CandidateFusion] ← RRF 融合 + 去重 → fused_candidates
        ↓
    [HttpRerankerClient] ← API Rerank 重排 → reranked_candidates
        ↓
    [ScoreGuard] ← 阈值过滤 + 兜底 → final_candidates
        ↓
    返回 list[Document]（给 RagSummarizeService 做上下文预算裁剪）

本模块职责边界（严格遵守计划书要求）：
    ✅ 只负责编排调用顺序和参数传递
    ✅ 封装「向量召回结果 → RetrievalCandidate」的适配代码
    ❌ 不实现具体的检索/融合/重排算法（由各子模块分别负责）
    ❌ 不做 LLM 调用和 prompt 拼接（那是 rag_service.py 的事）
"""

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
    """
    从 rag_conf 中安全解析 retrieval 级配置。

    返回字段：
        - mode            : "hybrid"（双路）/ "vector"（纯向量，兼容旧行为）/ "bm25"（纯关键词）
        - vector_top_k    : 向量召回的 k，默认 20（计划书推荐）
        - bm25_top_k      : BM25 召回的 k，默认 20（计划书推荐）
    """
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

    # 防御：top_k 非法值修正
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
    """
    混合检索编排器。

    对外只暴露 2 个接口：
        retrieve(query)        -> list[RetrievalCandidate]  （保留中间评分，便于 ExplainPanel）
        retrieve_documents(query) -> list[Document]          （还原为 LangChain Document，给 rag_service 用）

    典型使用方式（直接替换旧的 vector_store.as_retriever()）：
        retriever = HybridRetriever()
        docs = retriever.retrieve_documents("上海迪士尼必玩项目")
        # docs 已经是「去重 + 融合 + 重排 + 阈值过滤」后的最终结果
    """

    def __init__(
        self,
        *,
        vector_store_service: Optional[VectorStoreService] = None,
        bm25_retriever: Optional[BM25Retriever] = None,
        fusion: Optional[CandidateFusion] = None,
        reranker: Optional[BaseRerankerClient] = None,
        score_guard: Optional[ScoreGuard] = None,
    ):
        """
        初始化 HybridRetriever。

        所有子组件都「可选传入」：
            - 传入：测试时可以用 Mock 替换，方便单测。
            - 不传：内部自动创建，使用 rag_conf + 环境变量配置。
        """
        # ---------- retrieval 配置 ----------
        self._retrieval_cfg = _resolve_retrieval_config()
        self.mode: str = self._retrieval_cfg["mode"]
        self.vector_top_k: int = self._retrieval_cfg["vector_top_k"]
        self.bm25_top_k: int = self._retrieval_cfg["bm25_top_k"]

        # ---------- 子组件（传入 or 内部创建） ----------
        self.vector_store = vector_store_service or VectorStoreService()
        self.bm25 = bm25_retriever or BM25Retriever(vector_store_service=self.vector_store)
        self.fusion = fusion or CandidateFusion()
        self.reranker: BaseRerankerClient = reranker or HttpRerankerClient()
        self.score_guard = score_guard or ScoreGuard()

        logger.info(
            f"[HybridRetriever] 初始化完成：mode={self.mode}，"
            f"vector_top_k={self.vector_top_k}，bm25_top_k={self.bm25_top_k}"
        )

    # ------------------------------------------------------------------
    # 向量召回适配：把 Chroma 返回的 Document 包装成 RetrievalCandidate
    # ------------------------------------------------------------------
    def _vector_retrieve(self, query: str) -> list[RetrievalCandidate]:
        """
        调用 Chroma 向量相似度搜索，并把结果包装成 RetrievalCandidate 列表。

        为什么不在 vector_store.py 里改？
            - 计划书明确要求「VectorRetriever 复用现有 Chroma 检索能力，
              将 vector 结果转换成 RetrievalCandidate」，不修改 vector_store.py 原接口，
              避免影响旧代码（比如 vector_store.load_document()）。
            - 所以我们在这里写一个薄薄的适配层就够了。
        """
        # 快速路径：mode 明确不需要向量召回 → 返回空
        if self.mode not in ("hybrid", "vector"):
            return []

        try:
            # 通过 VectorStoreService.get_retriever(k=vector_top_k) 获取指定条数的向量检索器
            # 注意：不能直接用 vector_store.get_retriever()（那个读 rag_conf.rag.top_k，
            # 我们这里要按 retrieval.vector_top_k 来，所以手动用 vector_store.similarity_search()
            raw_docs = self.vector_store.vector_store.similarity_search(
                query=query,
                k=self.vector_top_k,
            )
        except Exception as exc:
            # 向量召回崩了 → 打日志 + 返回空（让 hybrid 模式下 BM25 单路顶上）
            logger.error(
                f"[HybridRetriever] 向量召回异常：query='{query[:80]}...' 错误={exc}",
                exc_info=True,
            )
            return []

        candidates: list[RetrievalCandidate] = []
        for idx, doc in enumerate(raw_docs):
            # Chroma similarity_search 的结果就是按相似度降序排列的
            rank = idx + 1  # 1-based 排名
            # LangChain Chroma 的 similarity_search 默认不返回 score，
            # 所以这里 score=None；后续会靠 RRF 的排名信息来融合，不受影响。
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

    # ------------------------------------------------------------------
    # BM25 召回适配（包装一层，防御异常）
    # ------------------------------------------------------------------
    def _bm25_retrieve(self, query: str) -> list[RetrievalCandidate]:
        """调用 BM25Retriever 做关键词召回，外面包一层异常防御。"""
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

    # ------------------------------------------------------------------
    # 核心编排：retrieve()
    # ------------------------------------------------------------------
    def retrieve(self, query: str) -> tuple[list[RetrievalCandidate], ScoreGuardResult]:
        """
        执行完整的 Hybrid Recall + Rerank 链路。

        返回 tuple：
            [0] 最终候选列表（list[RetrievalCandidate]，也等价于 ScoreGuardResult.candidates）
            [1] ScoreGuardResult 完整对象（带过滤条数、是否触发兜底等解释性信息）

        为什么要返回 tuple：
            - 调用方（如 rag_service.py）只关心候选文档时，可以只用 result[0]
            - 后续如果要做 ExplainPanel 展示中间过程信息，可以直接用 result[1]
        """
        if not query or not query.strip():
            empty_result = ScoreGuardResult(
                candidates=[],
                filtered_count=0,
                used_fallback=False,
                fallback_reason="query 为空",
            )
            return [], empty_result

        # 步骤1：双路召回（并行语义上，实际串行调用，顺序无影响）
        vector_cands = self._vector_retrieve(query)
        bm25_cands = self._bm25_retrieve(query)

        logger.info(
            f"[HybridRetriever] 步骤1-双路召回："
            f"向量 {len(vector_cands)} 条，BM25 {len(bm25_cands)} 条"
        )

        # 步骤2：单路模式跳过融合，直接把对应的那一路送后续阶段
        if self.mode == "vector":
            fused = vector_cands
            # 单路模式下，给每条候选打一个伪 fusion_score（按排名倒数，避免后面排序键缺失）
            for idx, c in enumerate(fused):
                if c.fusion_score is None:
                    c.fusion_score = 1.0 / (60 + idx + 1)
        elif self.mode == "bm25":
            fused = bm25_cands
            for idx, c in enumerate(fused):
                if c.fusion_score is None:
                    c.fusion_score = 1.0 / (60 + idx + 1)
        else:
            # hybrid 模式：走 RRF 融合 + 去重
            fused = self.fusion.merge(
                bm25_candidates=bm25_cands,
                vector_candidates=vector_cands,
            )

        if not fused:
            # 融合后就空了 → 不送 Rerank，直接构造空的 ScoreGuardResult 返回
            empty_guard = ScoreGuardResult(
                candidates=[],
                filtered_count=0,
                used_fallback=False,
                fallback_reason="两路召回 + 融合后没有候选（知识库可能为空）",
            )
            return [], empty_guard

        # 步骤3：API Rerank
        # fail_open 语义说明（修复 P3）：
        #   - 配置 fail_open=true  ：API 层的 HttpRerankerClient 会自己兜底回退 RRF；
        #                           即便有未预期异常，HybridRetriever 这层也兜底回退，保证用户体验不中断。
        #   - 配置 fail_open=false ：API 层 HttpRerankerClient 会抛 RerankError；
        #                           本层不再宽泛捕获所有 Exception 并兜底，而是把异常继续抛出去，
        #                           让工具健康检查、单元测试、调试场景能明确感知到失败，
        #                           不再出现「配置 fail_open=false 却悄悄降级」的语义污染。
        # 如何判断 fail_open：BaseRerankerClient 的具体实现类（如 HttpRerankerClient）
        # 会暴露 self.fail_open 属性；若实现类未暴露该属性，默认按 fail_open=True 安全兜底。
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
                # fail_open=false：原样抛出异常，不能吞
                logger.error(
                    f"[HybridRetriever] Rerank 阶段异常（fail_open=false → 继续抛出，不兜底）：{exc}",
                    exc_info=True,
                )
                raise

        logger.info(
            f"[HybridRetriever] 步骤3-Rerank："
            f"输入 {len(fused)} 条，输出 {len(reranked)} 条"
        )

        # 步骤4：ScoreGuard 阈值过滤 + 兜底
        guard_result: ScoreGuardResult = self.score_guard.filter(reranked)

        logger.info(
            f"[HybridRetriever] 全链路完成："
            f"最终输出 {len(guard_result.candidates)} 条候选；{guard_result.to_log_line()}"
        )
        return guard_result.candidates, guard_result

    # ------------------------------------------------------------------
    # 便利接口：retrieve_documents() → 直接返回 LangChain Document
    # ------------------------------------------------------------------
    def retrieve_documents(self, query: str) -> list[Document]:
        """
        对外暴露的最终接口（给 RagSummarizeService 调用）。

        对比旧的 rag_service 中 self.retriever.invoke(query)：
            - 旧：只做向量单路召回，返回 list[Document]
            - 新：做完整的 Hybrid Recall + Rerank 链路，返回 list[Document]
            - 返回类型完全一致，因此 RagSummarizeService 只需要把 retriever_docs()
              的内部实现切到这里即可，对外行为不变。
        """
        final_candidates, _ = self.retrieve(query)
        return [c.as_document() for c in final_candidates]
