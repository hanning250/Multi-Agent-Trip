"""
相关性阈值过滤与兜底模块（Score Guard Module）

本模块的职责：
    1. 接收 Rerank 之后的候选文档列表，根据「相关性阈值 min_score」过滤掉弱相关资料。
    2. 如果过滤后为空，根据兜底策略决定：是把弱相关资料也强行塞给 LLM（可能污染上下文，产生幻觉），
       还是直接返回空（让 RAG 明确回复「没有找到足够相关资料」，更安全。

为什么需要 ScoreGuard？
    计划书里第一版建议：「过滤后为空时直接让 RAG 返回资料不足，避免为了回答而污染上下文」。
    原因如下：
        - 如果只有 rerank_score 很低（例如 0.15）的文档被硬塞进上下文，
          LLM 很可能为了「回答得像那么回事」而胡编乱造，
          反而让用户以为回答的是对的，实际是基于弱相关资料脑补的。
        - 明确告知用户「知识库中暂时没有相关资料」，引导用户换个问法，
          长期体验比「看起来流畅但细节错误」的回答更好。

本模块职责边界（严格遵守计划书要求）：
    ✅ 只负责低相关过滤 + 兜底策略选择
    ❌ 不做 token 预算裁剪（context_budget.py 负责）
    ❌ 不调用模型 API
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from rag.types import RetrievalCandidate
from utils.config_handler import rag_conf
from utils.logger_handler import logger


# ------------------------------------------------------------------
# 兜底策略枚举
# ------------------------------------------------------------------
# "empty_safe"   : 过滤后为空 → 直接返回空（安全，不污染上下文，推荐第一版默认）
# "fallback_rrf" : 过滤后为空 → 回退到 RRF 融合分前 N 条，并在 metadata 上打低置信标记
FallbackStrategy = str  # 目前只支持上面两种，预留扩展空间
FALLBACK_EMPTY_SAFE: FallbackStrategy = "empty_safe"
FALLBACK_FALLBACK_RRF: FallbackStrategy = "fallback_rrf"


def _resolve_score_guard_config() -> dict:
    """
    从 rag_conf 中安全解析 ScoreGuard 相关配置。

    优先级：
        1. 先读 rerank 下的字段（min_score / top_k 与 rerank 模块共享，不用重复定义）
        2. 再读 retrieval.final_top_k 作为最终输出条数上限
        3. 兜底用经验值
    """
    rerank_cfg = rag_conf.get("rerank", {}) or {}
    retrieval_cfg = rag_conf.get("retrieval", {}) or {}
    guard_cfg = rag_conf.get("score_guard", {}) or {}

    # 相关性阈值（0~1，越大越严格）：0.35 是计划书的建议起步值
    min_score = float(
        guard_cfg.get("min_score")
        or rerank_cfg.get("min_score")
        or 0.35
    )

    # 最终输出条数上限（最后再剪一刀，避免 Rerank 输出太多）
    final_top_k = int(
        retrieval_cfg.get("final_top_k")
        or rerank_cfg.get("top_k")
        or 6
    )

    # 兜底策略：第一版默认 empty_safe
    strategy = str(
        guard_cfg.get("strategy")
        or FALLBACK_EMPTY_SAFE
    ).lower()
    if strategy not in (FALLBACK_EMPTY_SAFE, FALLBACK_FALLBACK_RRF):
        logger.warning(
            f"[ScoreGuard] 未知兜底策略 strategy={strategy}，回退到 empty_safe"
        )
        strategy = FALLBACK_EMPTY_SAFE

    # fallback_rrf 策略下，空的时候回退几条（默认 3 条）
    fallback_count = int(guard_cfg.get("fallback_count", 3))
    if fallback_count < 1:
        fallback_count = 3

    return {
        "min_score": min_score,
        "final_top_k": final_top_k,
        "strategy": strategy,
        "fallback_count": fallback_count,
    }


@dataclass
class ScoreGuardResult:
    """
    ScoreGuard 的输出包装类。

    除了最终候选列表之外，还把「为什么是这个结果」的原因一起返回，
    便于后续 ExplainPanel 展示或日志打印时说清楚。

    字段：
        - candidates             : 最终候选列表（可能为空）
        - filtered_count         : 被 min_score 过滤掉多少条
        - used_fallback            : 是否触发了兜底策略
        - fallback_reason        : 触发兜底的原因（人类可读字符串）
    """
    candidates: list[RetrievalCandidate]
    filtered_count: int = 0
    used_fallback: bool = False
    fallback_reason: str = ""

    def to_log_line(self) -> str:
        """把结果格式化为一行日志文本。"""
        msg = (
            f"最终输出候选 {len(self.candidates)} 条，"
            f"过滤 {self.filtered_count} 条弱相关；"
        )
        if self.used_fallback:
            msg += f"触发兜底: {self.fallback_reason}"
        else:
            msg += "未触发兜底"
        return msg


class ScoreGuard:
    """
    相关性阈值卫士。

    典型使用方式：
        guard = ScoreGuard()
        result = guard.filter(reranked_candidates)
        final_docs = [c.as_document() for c in result.candidates
    """

    def __init__(
        self,
        *,
        min_score: Optional[float] = None,
        final_top_k: Optional[int] = None,
        strategy: Optional[FallbackStrategy] = None,
        fallback_count: Optional[int] = None,
    ):
        """
        初始化 ScoreGuard。

        自定义参数都可选，不传则从 rag_conf 读取。
        """
        cfg = _resolve_score_guard_config()
        self.min_score: float = float(min_score) if min_score is not None else cfg["min_score"]
        self.final_top_k: int = int(final_top_k) if final_top_k is not None else cfg["final_top_k"]
        self.strategy: FallbackStrategy = strategy or cfg["strategy"]
        self.fallback_count: int = (
            int(fallback_count) if fallback_count is not None else cfg["fallback_count"]
        )

        # 防御性编程：final_top_k 和 fallback_count 至少为 ≥ 1
        if self.final_top_k < 1:
            logger.warning(f"[ScoreGuard] final_top_k={self.final_top_k} 非法，已修正为 6")
            self.final_top_k = 6
        if self.fallback_count < 1:
            self.fallback_count = 3

    # ------------------------------------------------------------------
    # 内部：选哪条分数做主排序键
    # ------------------------------------------------------------------
    @staticmethod
    def _candidate_sort_key(cand: RetrievalCandidate) -> float:
        """
        为候选文档生成一个「用于最终排序」的键（越大越靠前）。

        优先级：
            1. rerank_score      : 如果存在且 > 0 → 优先（API 认为高度相关）
            2. fusion_score    : 如果 rerank 缺失或失败时，回退到 RRF 融合分
            3. 原score       : 兜底用候选自己的打分（本路召回 score
            4. -999          : 全都没有时给极低的值
        """
        # 优先：rerank_score（且是有效的正分）
        if cand.rerank_score is not None and cand.rerank_score > 0:
            return float(cand.rerank_score)
        # 次优：fusion_score
        if cand.fusion_score is not None:
            return float(cand.fusion_score)
        # 兜底：候选自身 score
        if cand.score is not None:
            return float(cand.score)
        return -999.0

    # ------------------------------------------------------------------
    # 核心接口：filter
    # ------------------------------------------------------------------
    def filter(self, candidates: list[RetrievalCandidate]) -> ScoreGuardResult:
        """
        执行相关性阈值过滤 + 兜底策略 + 最终条数裁剪。

        处理流程：
            1. 先按「最终排序键」把 candidates 排好序（防止上游没排序也能按期望顺序走）
            2. 遍历 candidates，把 rerank_score ≥ min_score 的留下
            3. 如果留下的非空：截断到 final_top_k 条，返回
            4. 如果留下的为空：按 strategy 决定兜底
                - empty_safe   → 返回空
                - fallback_rrf → 回退 RRF 前 fallback_count 条，并打低置信标记

        参数:
            candidates: Rerank 之后的候选列表（也接受没经过 Rerank 的，
                        那种场景会自动回退到 fusion_score 排序）

        返回:
            ScoreGuardResult: 含最终候选、过滤条数、是否触发兜底
        """
        total = len(candidates)
        if total == 0:
            return ScoreGuardResult(
                candidates=[],
                filtered_count=0,
                used_fallback=False,
                fallback_reason="上游没有候选文档",
            )

        # 步骤1：先按最终排序键降序排好
        sorted_cands = sorted(candidates, key=self._candidate_sort_key, reverse=True)

        # --------------------------------------------------------------
        # 步骤2：用 min_score 过滤
        #   - 有 rerank_score 且 > 0 时：用 rerank_score 跟 min_score 比
        #   - 没有 rerank_score（Rerank 被跳过或 fail_open 兜底了）：
        #     → 为了不把所有候选都过滤掉，这一步直接全部保留（min_score 只约束 Rerank 结果）
        # --------------------------------------------------------------
        has_any_rerank_score: bool = any(
            c.rerank_score is not None and c.rerank_score > 0
            for c in sorted_cands
        )

        kept_after_filter: list[RetrievalCandidate] = []
        if has_any_rerank_score:
            for c in sorted_cands:
                has_valid_rerank = (
                    c.rerank_score is not None and c.rerank_score > 0
                )
                score = c.rerank_score if has_valid_rerank else None
                if score is not None and score >= self.min_score:
                    kept_after_filter.append(c)
        else:
            # Rerank 完全没生效 → 不过滤，保留全部（相当于 RRF 排序）
            kept_after_filter = list(sorted_cands)

        filtered_count = total - len(kept_after_filter)

        # --------------------------------------------------------------
        # 步骤3：非空 → 裁剪到 final_top_k，直接返回
        # --------------------------------------------------------------
        if kept_after_filter:
            final_cands = kept_after_filter[: self.final_top_k]
            result = ScoreGuardResult(
                candidates=final_cands,
                filtered_count=filtered_count,
                used_fallback=False,
            )
            logger.info(f"[ScoreGuard] {result.to_log_line()}")
            return result

        # --------------------------------------------------------------
        # 步骤4：过滤后为空 → 触发兜底策略
        # --------------------------------------------------------------
        if self.strategy == FALLBACK_EMPTY_SAFE:
            # 安全兜底：直接返回空，让上层 RAG 明确告诉用户资料不足
            result = ScoreGuardResult(
                candidates=[],
                filtered_count=filtered_count,
                used_fallback=True,
                fallback_reason=(
                    f"empty_safe：所有 {total} 条候选 rerank_score 均 < min_score={self.min_score}，"
                    f"为避免弱相关资料污染上下文，返回空。建议用户换个问法或补充知识库。"
                ),
            )
            logger.warning(f"[ScoreGuard] {result.to_log_line()}")
            return result

        # FALLBACK_FALLBACK_RRF：回退 RRF 前 N 条，打低置信标记
        # 注意：sorted_cands 已按排序键排好序了（没有 rerank_score 时已按 fusion_score 排）
        fallback_cands = sorted_cands[: self.fallback_count]
        # 给每条候选打「低置信兜底」标记（写在 metadata，便于 ExplainPanel 展示
        for c in fallback_cands:
            meta = dict(c.doc.metadata or {})
            meta["_score_guard_fallback"] = True
            meta["_score_guard_reason"] = (
                f"所有候选 rerank_score 均 < {self.min_score}，兜底取前 {self.fallback_count} 条"
            )
            c.doc.metadata = meta

        result = ScoreGuardResult(
            candidates=fallback_cands[: self.final_top_k],
            filtered_count=filtered_count,
            used_fallback=True,
            fallback_reason=(
                f"fallback_rrf：所有 {total} 条候选 rerank_score < min_score={self.min_score}，"
                f"回退前 {len(fallback_cands)} 条（已打低置信标记）。"
            ),
        )
        logger.warning(f"[ScoreGuard] {result.to_log_line()}")
        return result
