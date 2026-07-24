"""
候选融合模块（Candidate Fusion Module）

本模块的职责：
    1. 把多路召回结果（BM25 关键词召回 + 向量语义召回）合并成一个候选池。
    2. 对候选池做去重（同一份资料可能被两路召回都命中）。
    3. 使用 RRF（Reciprocal Rank Fusion，倒数排名融合）算法给每个候选打综合分。
    4. 按融合分数降序排列，截取 fusion_top_k 条，送给下一阶段的 API Rerank。

什么是 RRF？
    RRF 是「不用训练、调参成本极低」的多路召回融合算法，公式非常简单：
        rrf_score = Σ 1 / (rrf_k + rank_of_each_recall_source)

    直观理解：
        - 假设一份 chunk 在 BM25 召回中排第 3 名（rank=3），在向量召回中排第 5 名（rank=5）
        - rrf_k 取默认值 60（业界经验值）
        - 它的 RRF 综合分 = 1/(60+3) + 1/(60+5) ≈ 0.0159 + 0.0154 ≈ 0.0313
        - 如果另一份 chunk 只在 BM25 中排第 1 名，向量召回没进榜 → 得分 = 1/61 ≈ 0.0164
        - 显然，被「两路召回都排在前面」的 chunk 分数更高，优先送进 Rerank。

为什么选择 RRF（而不是把两路的 score 直接加权求和）？
    - BM25 的得分和向量相似度得分的「量纲完全不同」：BM25 可能是 12.34，
      余弦相似度可能是 0.78，直接加权的权重几乎没法调。
    - RRF 只依赖「排名」而不依赖「原始分数」，天然规避了量纲不一致问题。
    - RRF 对不同质量的召回源鲁棒性很好，是工业界 hybrid recall 的标配方案。

本模块职责边界（严格遵守计划书要求）：
    ✅ 只做去重、RRF 打分、截断 fusion_top_k
    ❌ 不调用任何模型（包括本地模型和 API 模型）
    ❌ 不关心 LLM、prompt、budget 等业务逻辑
"""

from __future__ import annotations

from typing import Optional

from rag.types import RetrievalCandidate
from utils.config_handler import rag_conf
from utils.logger_handler import logger


def _resolve_fusion_config() -> dict:
    """
    从 rag_conf 中安全地读取 fusion 配置。

    为什么需要「安全读取」：
        用户可能还没升级 rag.yml（旧配置里没有 retrieval / bm25 / fusion / rerank 字段），
        我们不能因为用户没写新配置就抛异常让程序崩掉。
        这里使用「逐层 get + 默认值」的方式，确保老配置也能跑。

    返回的配置字典包含：
        - rrf_k          : RRF 公式中的平滑系数 k，默认 60
        - fusion_top_k   : 融合后送给 Rerank 的候选数上限，默认 30
        - method         : 融合方法名（目前只支持 rrf，预留扩展）
    """
    retrieval_cfg = rag_conf.get("retrieval", {}) or {}
    fusion_cfg = rag_conf.get("fusion", {}) or {}

    return {
        # RRF 的 k 值：经验值 60（根据 Cohere RAG 白皮书和多篇实践文章，60 是稳妥起点）
        "rrf_k": int(fusion_cfg.get("rrf_k", 60)),
        # 送给 API Rerank 的候选数上限
        # 计划书推荐值 30：对 API 来说一次请求 ~30 条文档在 token 和延迟之间比较平衡
        "fusion_top_k": int(retrieval_cfg.get("fusion_top_k", 30)),
        # 融合方法：预留扩展位，目前只用 rrf
        "method": str(fusion_cfg.get("method", "rrf")).lower(),
    }


class CandidateFusion:
    """
    候选融合器（去重 + RRF 打分 + 截断）。

    典型使用方式：
        fusion = CandidateFusion()
        final_candidates = fusion.merge(
            bm25_candidates=[...],
            vector_candidates=[...],
        )
        # final_candidates 已经按 RRF 综合分降序排列，最多 fusion_top_k 条
    """

    def __init__(self, *, rrf_k: Optional[int] = None, fusion_top_k: Optional[int] = None):
        """
        初始化融合器。

        参数都可选：
            - rrf_k         : 不传则从 YAML 读，再兜底 60
            - fusion_top_k  : 不传则从 YAML 读，再兜底 30
        """
        cfg = _resolve_fusion_config()
        self.rrf_k: int = int(rrf_k) if rrf_k is not None else cfg["rrf_k"]
        self.fusion_top_k: int = (
            int(fusion_top_k) if fusion_top_k is not None else cfg["fusion_top_k"]
        )
        self.method: str = cfg["method"]

        # 防御性编程：保证 rrf_k ≥ 1，避免除以 0
        if self.rrf_k < 1:
            logger.warning(f"[Fusion] rrf_k={self.rrf_k} 非法，已修正为 60")
            self.rrf_k = 60
        # fusion_top_k 至少为 1（否则 Rerank 永远空）
        if self.fusion_top_k < 1:
            logger.warning(f"[Fusion] fusion_top_k={self.fusion_top_k} 非法，已修正为 30")
            self.fusion_top_k = 30

    # ------------------------------------------------------------------
    # 核心接口
    # ------------------------------------------------------------------
    def merge(
        self,
        *,
        bm25_candidates: Optional[list[RetrievalCandidate]] = None,
        vector_candidates: Optional[list[RetrievalCandidate]] = None,
    ) -> list[RetrievalCandidate]:
        """
        把 BM25 和向量两路召回结果做去重、RRF 打分、截断。

        参数:
            bm25_candidates  : BM25 召回返回的候选（已按相关性排序，rank 已赋值）
            vector_candidates: 向量召回返回的候选（已按相似度排序，rank 已赋值）

        返回:
            list[RetrievalCandidate]: 融合后的候选列表，满足：
                - 无重复（按 RetrievalCandidate.get_dedup_key() 去重）
                - 每条都已赋值 fusion_score
                - 按 fusion_score 降序排列
                - 最多 fusion_top_k 条
        """
        bm25_list: list[RetrievalCandidate] = list(bm25_candidates or [])
        vector_list: list[RetrievalCandidate] = list(vector_candidates or [])

        # 极端边界：两路都空 → 直接返回空
        if not bm25_list and not vector_list:
            return []

        # --------------------------------------------------------------
        # 步骤1：去重（按 dedup_key 合并）
        #   - 同一个 chunk 被两路都召回时，保留两份 rank 信息
        #   - 只被一路召回的，直接入池
        # --------------------------------------------------------------
        # key  = dedup_key
        # value = {"vector": candidate 或 None, "bm25": candidate 或 None}
        merged_pool: dict[str, dict[str, Optional[RetrievalCandidate]]] = {}

        for cand in vector_list:
            key = cand.get_dedup_key()
            bucket = merged_pool.setdefault(key, {"vector": None, "bm25": None})
            bucket["vector"] = cand

        for cand in bm25_list:
            key = cand.get_dedup_key()
            bucket = merged_pool.setdefault(key, {"vector": None, "bm25": None})
            bucket["bm25"] = cand

        logger.debug(
            f"[Fusion] 去重前：向量召回 {len(vector_list)} 条 + BM25 召回 {len(bm25_list)} 条，"
            f"去重后：{len(merged_pool)} 个唯一片段"
        )

        # --------------------------------------------------------------
        # 步骤2：按 RRF 公式计算融合分
        #   rrf_score = 1/(rrf_k + bm25_rank) + 1/(rrf_k + vector_rank)
        #   （某一路没召回到时，那一项就为 0）
        # --------------------------------------------------------------
        fused: list[RetrievalCandidate] = []
        for key, bucket in merged_pool.items():
            vc: Optional[RetrievalCandidate] = bucket["vector"]
            bc: Optional[RetrievalCandidate] = bucket["bm25"]

            # 以「有值的那一路」作为基础 candidate 对象，写入 fusion_score
            # 优先用 vector 召回的 Document（因为向量相似度评分通常更稳定），
            # 其次用 BM25 的；极端情况下两路都有值，取 vector 那份作为 doc 即可
            base: RetrievalCandidate = vc or bc  # type: ignore[assignment]
            # 这里 base 不可能是 None，因为 bucket 要么有 vector 要么有 bm25（否则不会进 merged_pool）
            assert base is not None, "[Fusion] 发现两路都为空的 dedup bucket，逻辑异常"

            # 收集两路的 rank（某一路没召回到时，该路贡献 0 分）
            vector_rank = vc.rank if vc is not None else None
            bm25_rank = bc.rank if bc is not None else None

            # 计算 RRF 融合分
            score = 0.0
            if vector_rank is not None and vector_rank > 0:
                score += 1.0 / (self.rrf_k + vector_rank)
            if bm25_rank is not None and bm25_rank > 0:
                score += 1.0 / (self.rrf_k + bm25_rank)

            # 写入 fusion_score，并把 source 标记为 hybrid
            base.fusion_score = score
            base.source = "hybrid"
            fused.append(base)

        # --------------------------------------------------------------
        # 步骤3：按 fusion_score 降序排列，截取 fusion_top_k
        # --------------------------------------------------------------
        fused.sort(key=lambda c: c.fusion_score or 0.0, reverse=True)
        result = fused[: self.fusion_top_k]

        logger.info(
            f"[Fusion] RRF(k={self.rrf_k}) 完成，"
            f"送出 {len(result)}/{self.fusion_top_k} 条候选给 Rerank"
        )
        return result
