"""Hybrid Recall + Rerank 最小验证脚本。

用途：
    由用户在终端手动运行，验证当前 RAG 检索链路是否按预期经过：
    BM25 召回 -> 向量召回 -> RRF 融合 -> API Rerank -> ScoreGuard 过滤。

运行示例：
    python validate_hybrid_rerank.py
    python validate_hybrid_rerank.py --query "上海迪士尼亲子游怎么玩"
    python validate_hybrid_rerank.py --query "去成都旅游有什么安全注意事项" --load-documents
    python validate_hybrid_rerank.py --query "上海迪士尼亲子游怎么玩" --no-rerank

说明：
    - 本脚本不会调用 LLM 生成答案，只验证检索链路，成本更低、定位更直接。
    - 如果未配置 Rerank API 且 fail_open=true，脚本应能看到 rerank 被跳过/回退，但 RRF 结果仍继续进入 ScoreGuard。
    - 如果向量召回需要 embedding，请确保已配置 DASHSCOPE_API_KEY。
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Iterable


PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rag.hybrid_retriever import HybridRetriever  # noqa: E402
from rag.reranker import _resolve_rerank_config  # noqa: E402
from rag.score_guard import ScoreGuardResult  # noqa: E402
from rag.types import RetrievalCandidate  # noqa: E402
from rag.vector_store import VectorStoreService  # noqa: E402
from utils.config_handler import rag_conf  # noqa: E402


DEFAULT_QUERY = "上海迪士尼亲子游怎么玩"
PREVIEW_LIMIT = 90


def mask_bool(value: str | None) -> str:
    "已配置" if value else "未配置"
    return "已配置" if value else "未配置"


def preview(text: str, limit: int = PREVIEW_LIMIT) -> str:
    normalized = " ".join((text or "").split())
    if len(normalized) <= limit:
        return normalized
    return normalized[:limit] + "..."


def print_config_summary() -> None:
    retrieval = rag_conf.get("retrieval", {}) or {}
    bm25 = rag_conf.get("bm25", {}) or {}
    fusion = rag_conf.get("fusion", {}) or {}
    rerank = rag_conf.get("rerank", {}) or {}
    score_guard = rag_conf.get("score_guard", {}) or {}
    rag = rag_conf.get("rag", {}) or {}
    llm = rag_conf.get("llm", {}) or {}

    resolved_rerank = _resolve_rerank_config()

    print("\n========== 配置摘要 ==========")
    print(f"retrieval.mode       = {retrieval.get('mode')}")
    print(f"retrieval.vector_top_k = {retrieval.get('vector_top_k')}")
    print(f"retrieval.bm25_top_k   = {retrieval.get('bm25_top_k')}")
    print(f"retrieval.fusion_top_k = {retrieval.get('fusion_top_k')}")
    print(f"retrieval.final_top_k  = {retrieval.get('final_top_k')}")
    print(f"bm25.enabled        = {bm25.get('enabled')}")
    print(f"bm25.tokenizer      = {bm25.get('tokenizer')}")
    print(f"fusion.method       = {fusion.get('method')}")
    print(f"fusion.rrf_k        = {fusion.get('rrf_k')}")
    print(f"rerank.enabled      = {rerank.get('enabled')}")
    print(f"rerank.provider     = {rerank.get('provider')}")
    print(f"rerank.model        = {rerank.get('model')}")
    print(f"rerank.top_k        = {rerank.get('top_k')}")
    print(f"rerank.min_score    = {rerank.get('min_score')}")
    print(f"rerank.fail_open    = {rerank.get('fail_open')}")
    # 显示 "当前 API Key 实际是读哪个环境变量名来的"，方便确认"优先用 DASHSCOPE_API_KEY
    # 而不是 RERANK_API_KEY 生效"
    env_name_for_key = (
        str(rerank.get("api_key_env") or "").strip() or "DASHSCOPE_API_KEY"
    )
    print(f"rerank.api_key_env  = {env_name_for_key}")
    # endpoint 实际值（已经过 _resolve_rerank_config 解析，YAML 留空会命中代码常量）
    actual_ep = resolved_rerank.get("endpoint") or "未解析到 endpoint"
    # 再判断来源：跟代码常量一样就标 "常量 DEFAULT_RERANK_ENDPOINT"，否则标 "YAML 配置"
    from rag.reranker import DEFAULT_RERANK_ENDPOINT  # noqa: E402
    ep_source = (
        "常量 DEFAULT_RERANK_ENDPOINT"
        if actual_ep == DEFAULT_RERANK_ENDPOINT
        else "YAML 里显式填写的 endpoint"
    )
    print(f"rerank.endpoint     = {actual_ep}    [{ep_source}]")
    print(f"rerank.api_key      = {mask_bool(resolved_rerank.get('api_key'))}")
    print(
        f"  🔑 实际读到的 Key 来源: 环境变量 ${env_name_for_key}"
        + (
            "    ✅ 已按要求优先使用 DASHSCOPE_API_KEY"
            if env_name_for_key == "DASHSCOPE_API_KEY"
            else "    ⚠️ 当前未用 DASHSCOPE_API_KEY，若想共用 LLM 的 Key 请改 YAML 的 api_key_env"
        )
    )
    print(f"score_guard.strategy = {score_guard.get('strategy')}")
    print(f"rag.max_context_tokens = {rag.get('max_context_tokens')}")
    print(f"llm.context_window  = {llm.get('context_window')}")
    print(f"env.DASHSCOPE_API_KEY = {mask_bool(os.environ.get('DASHSCOPE_API_KEY'))}")
    print(f"env.RERANK_API_KEY    = {mask_bool(os.environ.get('RERANK_API_KEY'))}")
    print(f"env.RERANK_API_BASE_URL = {mask_bool(os.environ.get('RERANK_API_BASE_URL'))}")


def print_candidates(title: str, candidates: Iterable[RetrievalCandidate], limit: int) -> None:
    items = list(candidates)
    print(f"\n========== {title}: {len(items)} 条 ==========")
    if not items:
        print("无候选。")
        return

    for index, cand in enumerate(items[:limit], start=1):
        meta = cand.doc.metadata or {}
        print(
            f"[{index}] source={cand.source} "
            f"rank={cand.rank} "
            f"score={cand.score} "
            f"fusion={cand.fusion_score} "
            f"rerank={cand.rerank_score}"
        )
        print(
            "    key="
            + cand.get_dedup_key()
            + f" | document_id={meta.get('document_id')}"
            + f" | chunk_index={meta.get('chunk_index')}"
            + f" | chunk_id={meta.get('chunk_id')}"
        )
        print(f"    text={preview(cand.doc.page_content)}")


def print_guard_result(result: ScoreGuardResult) -> None:
    print("\n========== ScoreGuard 结果 ==========")
    print(f"final_count     = {len(result.candidates)}")
    print(f"filtered_count  = {result.filtered_count}")
    print(f"used_fallback   = {result.used_fallback}")
    print(f"fallback_reason = {result.fallback_reason or '无'}")


def build_fused_candidates(retriever: HybridRetriever, query: str) -> tuple[list[RetrievalCandidate], list[RetrievalCandidate], list[RetrievalCandidate]]:
    vector_candidates = retriever._vector_retrieve(query)
    bm25_candidates = retriever._bm25_retrieve(query)

    if retriever.mode == "vector":
        fused = vector_candidates
        for index, cand in enumerate(fused, start=1):
            cand.fusion_score = cand.fusion_score or 1.0 / (60 + index)
    elif retriever.mode == "bm25":
        fused = bm25_candidates
        for index, cand in enumerate(fused, start=1):
            cand.fusion_score = cand.fusion_score or 1.0 / (60 + index)
    else:
        fused = retriever.fusion.merge(
            bm25_candidates=bm25_candidates,
            vector_candidates=vector_candidates,
        )

    return vector_candidates, bm25_candidates, fused


def validate(args: argparse.Namespace) -> int:
    print_config_summary()

    print("\n========== 初始化 ==========")
    print(f"query = {args.query}")
    vector_store = VectorStoreService()

    if args.load_documents:
        print("正在加载/增量更新知识库文档：VectorStoreService.load_document()")
        vector_store.load_document()
        print("知识库加载完成。")
    else:
        print("跳过知识库加载。如 Chroma 为空，请加 --load-documents 重新运行。")

    retriever = HybridRetriever(vector_store_service=vector_store)

    vector_candidates, bm25_candidates, fused_candidates = build_fused_candidates(
        retriever,
        args.query,
    )

    print_candidates("向量召回", vector_candidates, args.show)
    print_candidates("BM25 召回", bm25_candidates, args.show)
    print_candidates("RRF 融合后", fused_candidates, args.show)

    if args.no_rerank:
        print("\n========== Rerank ==========")
        print("已通过 --no-rerank 跳过 API Rerank。")
        reranked_candidates = fused_candidates
    else:
        print("\n========== Rerank ==========")
        reranked_candidates = retriever.reranker.rerank(args.query, fused_candidates)
        print_candidates("Rerank 后", reranked_candidates, args.show)

    guard_result = retriever.score_guard.filter(reranked_candidates)
    print_guard_result(guard_result)
    print_candidates("最终进入上下文的候选", guard_result.candidates, args.show)

    print("\n========== 快速判断 ==========")
    if not vector_candidates and not bm25_candidates:
        print("未召回任何候选：优先检查知识库是否已入库、DASHSCOPE_API_KEY 是否可用。")
    elif not guard_result.candidates:
        print("召回链路有候选，但最终为空：通常是 rerank.min_score 偏高，或 query 与知识库确实不相关。")
    else:
        print("链路可用：已有候选通过 ScoreGuard，可进入 RAG 上下文。")

    if not args.no_rerank and fused_candidates and all(c.rerank_score is None for c in reranked_candidates):
        print("注意：Rerank 未写入 rerank_score，可能是 rerank.enabled=false 或 fail_open 回退到 RRF。")

    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="验证 Hybrid Recall + API Rerank 检索链路。",
    )
    parser.add_argument(
        "--query",
        default=DEFAULT_QUERY,
        help=f"测试 query，默认：{DEFAULT_QUERY}",
    )
    parser.add_argument(
        "--load-documents",
        action="store_true",
        help="先执行知识库增量入库，再验证检索链路。首次运行或数据变更后建议使用。",
    )
    parser.add_argument(
        "--no-rerank",
        action="store_true",
        help="跳过 API Rerank，只验证 BM25 + Vector + RRF + ScoreGuard。",
    )
    parser.add_argument(
        "--show",
        type=int,
        default=5,
        help="每个阶段最多展示多少条候选，默认 5。",
    )
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(validate(parse_args()))