"""RAG 检索评估脚本（第一阶段：仅检索指标）。

用途：
    读取评估集（eval/datasets/rag_eval.jsonl），逐条执行检索，
    计算 Hit@K / MRR@K / Recall@K，输出 CSV + Markdown 报告。

运行方式：
    python eval/run_retrieval_eval.py
    python eval/run_retrieval_eval.py --dataset eval/datasets/rag_eval.jsonl
    python eval/run_retrieval_eval.py --top-k 5 --ks 1,3,5
    python eval/run_retrieval_eval.py --load-documents
    python eval/run_retrieval_eval.py --mode vector
    python eval/run_retrieval_eval.py --no-rerank
    python eval/run_retrieval_eval.py --vector-top-k 20 --bm25-top-k 20

输出：
    eval/reports/retrieval_eval_YYYYMMDD_HHMMSS.csv    — 详细结果（每条样本的得分）
    eval/reports/retrieval_eval_YYYYMMDD_HHMMSS.md     — 汇总报告（含配置参数和均值）

评估集格式（JSONL）：
    每行一个 JSON 对象，至少包含：
        id                 : 样本唯一标识
        question           : 用户问题
        expected_sources   : 期望命中的来源列表，每个元素含 source_path（可选 page）

指标说明：
    Hit@K    : 前 K 条结果中是否至少命中一条正确来源（0/1，求均值即命中率）
    MRR@K    : 第一条正确来源的排名倒数（排名越靠前分越高）
    Recall@K : 前 K 条结果覆盖了多少比例的期望来源

路径归一化：
    评估集的 source_path 使用相对项目根的路径（如 data/xxx.txt），
    评估时会自动调用 canonicalize_source_path() 转换成和 metadata 一致的格式，
    确保路径匹配不会因为绝对路径/大小写差异而失败。
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from eval.metrics import (  # noqa: E402
    compute_all_retrieval_metrics,
    average_metrics,
    hit_at_k,
)
from rag.document_registry import canonicalize_source_path  # noqa: E402
from rag.vector_store import VectorStoreService  # noqa: E402
from rag.hybrid_retriever import HybridRetriever  # noqa: E402
from rag.bm25_retriever import BM25Retriever  # noqa: E402
from rag.score_guard import ScoreGuard  # noqa: E402
from utils.config_handler import chroma_conf, rag_conf  # noqa: E402
from utils.path_tool import get_abs_path  # noqa: E402

DEFAULT_DATASET = "eval/datasets/rag_eval.jsonl"
REPORTS_DIR = "eval/reports"
DEFAULT_KS = (1, 3, 5)


def load_eval_dataset(dataset_path: str) -> list[dict[str, Any]]:
    """加载 JSONL 格式的评估集。"""
    abs_path = get_abs_path(dataset_path)
    samples: list[dict[str, Any]] = []
    with open(abs_path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                samples.append(json.loads(line))
            except json.JSONDecodeError as e:
                print(f"⚠️  第 {line_no} 行 JSON 解析失败，跳过：{e}")
    return samples


def normalize_source_for_matching(path: str) -> str:
    """把相对/绝对路径统一成 registry 使用的稳定字符串。"""
    if not path:
        return ""
    raw_path = Path(path)
    if raw_path.is_absolute():
        return canonicalize_source_path(str(raw_path))
    return canonicalize_source_path(get_abs_path(path))


def expected_to_tuples(expected_sources: list[dict[str, Any]]) -> list[tuple[str, int | None]]:
    """把 expected_sources 转成 (source_path, page) 元组列表，路径已归一化。"""
    result: list[tuple[str, int | None]] = []
    for src in expected_sources:
        path = str(src.get("source_path") or "")
        path = normalize_source_for_matching(path)
        page = src.get("page")
        if page is not None:
            try:
                page = int(page)
            except (ValueError, TypeError):
                page = None
        result.append((path, page))
    return result


def docs_to_source_list(docs: list[Any]) -> list[dict[str, Any]]:
    """把检索到的 Document 列表转成指标模块需要的 source 字典列表，路径已归一化。"""
    result: list[dict[str, Any]] = []
    for doc in docs:
        meta = doc.metadata or {}
        source_path = meta.get("source_path") or meta.get("source") or ""
        source_path = normalize_source_for_matching(source_path)
        result.append({
            "source_path": source_path,
            "page": meta.get("page"),
        })
    return result


def collect_experiment_config(
    top_k: int,
    ks: tuple[int, ...],
    mode: str,
    vector_top_k: int,
    bm25_top_k: int,
    fusion_top_k: int,
    final_top_k: int,
    rerank_enabled: bool,
    min_score: float,
) -> dict[str, Any]:
    """收集当前实验的配置参数，写入报告便于对比。"""
    return {
        "parser_version": str(chroma_conf.get("parser_version", "unknown")),
        "chunk_size": chroma_conf.get("chunk_size", "unknown"),
        "chunk_overlap": chroma_conf.get("chunk_overlap", "unknown"),
        "top_k": top_k,
        "ks": ",".join(str(k) for k in ks),
        "retrieval_mode": mode,
        "vector_top_k": vector_top_k,
        "bm25_top_k": bm25_top_k,
        "fusion_top_k": fusion_top_k,
        "final_top_k": final_top_k,
        "rerank_enabled": "true" if rerank_enabled else "false",
        "min_score": min_score,
        "embedding_model": str(rag_conf.get("embedding_model_name") or chroma_conf.get("embedding_model_name") or "unknown"),
        "collection_name": chroma_conf.get("collection_name", "unknown"),
    }


def run_evaluation(
    dataset_path: str,
    top_k: int,
    ks: tuple[int, ...],
    load_documents: bool,
    mode: str,
    no_rerank: bool,
    vector_top_k: int,
    bm25_top_k: int,
    fusion_top_k: int,
    final_top_k: int,
    min_score: float,
) -> tuple[list[dict[str, Any]], dict[str, float], dict[str, Any]]:
    """执行完整的检索评估，返回（逐条结果, 平均指标, 配置信息）。"""
    print("初始化向量库...")
    vector_store = VectorStoreService()

    if load_documents:
        print("加载知识库文档（增量入库）...")
        vector_store.load_document()
        print("知识库加载完成。")

    print(f"检索模式：{mode}")
    print(f"参数：vector_top_k={vector_top_k}, bm25_top_k={bm25_top_k}, "
          f"fusion_top_k={fusion_top_k}, final_top_k={final_top_k}, "
          f"min_score={min_score}, rerank={'禁用' if no_rerank else '启用'}")

    # 加载评估集
    print(f"加载评估集：{dataset_path}")
    samples = load_eval_dataset(dataset_path)
    print(f"共 {len(samples)} 条评估样本。\n")

    per_sample_results: list[dict[str, Any]] = []
    all_metrics: list[dict[str, float]] = []

    bm25_retriever = None
    hybrid_retriever = None
    if mode == "bm25":
        bm25_retriever = BM25Retriever(vector_store_service=vector_store)
    elif mode == "hybrid":
        hybrid_retriever = HybridRetriever(vector_store_service=vector_store)
        hybrid_retriever.vector_top_k = vector_top_k
        hybrid_retriever.bm25_top_k = bm25_top_k
        hybrid_retriever.fusion.fusion_top_k = fusion_top_k
        hybrid_retriever.score_guard = ScoreGuard(
            min_score=min_score,
            final_top_k=final_top_k,
        )

    for idx, sample in enumerate(samples, start=1):
        qid = sample.get("id", f"q{idx:03d}")
        question = sample.get("question", "")
        expected = expected_to_tuples(sample.get("expected_sources", []))

        if not question:
            print(f"[{qid}] 跳过（无 question 字段）")
            continue

        # 执行检索
        if mode == "vector":
            raw_docs = vector_store.vector_store.similarity_search(
                query=question,
                k=vector_top_k,
            )
            docs = raw_docs[:top_k]
        elif mode == "bm25":
            assert bm25_retriever is not None
            bm25_cands = bm25_retriever.retrieve(question, top_k=bm25_top_k)
            docs = [c.doc for c in bm25_cands[:top_k]]
        else:
            assert hybrid_retriever is not None
            vector_cands = hybrid_retriever._vector_retrieve(question)
            bm25_cands = hybrid_retriever._bm25_retrieve(question)
            fused = hybrid_retriever.fusion.merge(
                bm25_candidates=bm25_cands,
                vector_candidates=vector_cands,
            )

            if not no_rerank:
                try:
                    fused = hybrid_retriever.reranker.rerank(question, fused)
                except Exception as e:
                    print(f"  Rerank 失败，回退 RRF：{e}")

            guard_result = hybrid_retriever.score_guard.filter(fused)
            docs = [c.doc for c in guard_result.candidates[:top_k]]

        # 转成 source 列表（路径已归一化）
        retrieved_sources = docs_to_source_list(docs)

        # 计算指标
        metrics = compute_all_retrieval_metrics(retrieved_sources, expected, ks=ks)

        # hit_at_any 通过 hit_at_k(retrieved, expected, len(retrieved)) 实现
        hit_any = hit_at_k(retrieved_sources, expected, len(retrieved_sources)) == 1.0

        # 命中详情（前 3 条来源）
        top_sources = [s["source_path"] for s in retrieved_sources[:3]]

        row = {
            "id": qid,
            "question": question,
            "expected_count": len(expected),
            "retrieved_count": len(docs),
            "top3_sources": "; ".join(top_sources),
            "hit_at_any": "✓" if hit_any else "✗",
            **metrics,
        }
        per_sample_results.append(row)
        all_metrics.append(metrics)

        hit_str = "✓" if hit_any else "✗"
        print(f"[{idx:2d}/{len(samples)}] {qid}  {hit_str}  {question[:40]}...")

    # 计算均值
    avg = average_metrics(all_metrics)

    # 收集配置
    config = collect_experiment_config(
        top_k=top_k,
        ks=ks,
        mode=mode,
        vector_top_k=vector_top_k,
        bm25_top_k=bm25_top_k,
        fusion_top_k=fusion_top_k,
        final_top_k=final_top_k,
        rerank_enabled=not no_rerank,
        min_score=min_score,
    )

    return per_sample_results, avg, config


def write_csv_report(
    per_sample_results: list[dict[str, Any]],
    avg_metrics: dict[str, float],
    config: dict[str, Any],
    report_path: str,
) -> None:
    """把评估结果写入 CSV 文件。"""
    Path(report_path).parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(per_sample_results[0].keys()) if per_sample_results else []

    with open(report_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in per_sample_results:
            writer.writerow(row)

        writer.writerow({})
        avg_row = {k: "" for k in fieldnames}
        avg_row["id"] = "AVERAGE"
        for key, value in avg_metrics.items():
            if key in avg_row:
                avg_row[key] = round(value, 4)
        writer.writerow(avg_row)

        writer.writerow({})
        config_row = {k: "" for k in fieldnames}
        config_row["id"] = "CONFIG"
        config_row["question"] = json.dumps(config, ensure_ascii=False)
        writer.writerow(config_row)


def write_markdown_report(
    per_sample_results: list[dict[str, Any]],
    avg_metrics: dict[str, float],
    config: dict[str, Any],
    ks: tuple[int, ...],
    report_path: str,
) -> None:
    """生成 Markdown 格式的评估报告。"""
    Path(report_path).parent.mkdir(parents=True, exist_ok=True)

    lines: list[str] = []
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    lines.append(f"# RAG 检索评估报告\n")
    lines.append(f"**生成时间**：{now}\n")

    lines.append("## 实验配置\n")
    lines.append("| 参数 | 值 |")
    lines.append("|------|----|")
    for key, value in config.items():
        lines.append(f"| {key} | {value} |")
    lines.append("")

    lines.append("## 整体指标\n")
    lines.append("| 指标 | 分数 |")
    lines.append("|------|------|")
    for key, value in sorted(avg_metrics.items()):
        lines.append(f"| {key} | {value:.4f} |")
    lines.append("")

    lines.append("## 逐条结果\n")
    display_cols = ["id", "hit_at_any", "question"] + [f"hit_at_{k}" for k in ks] + [f"mrr_at_{ks[-1]}", f"recall_at_{ks[-1]}"]
    header = "| " + " | ".join(display_cols) + " |"
    sep = "|" + "|".join(["---"] * len(display_cols)) + "|"
    lines.append(header)
    lines.append(sep)

    for row in per_sample_results:
        values = []
        for col in display_cols:
            v = row.get(col, "")
            if isinstance(v, float):
                values.append(f"{v:.4f}")
            else:
                text = str(v)
                if col == "question" and len(text) > 40:
                    text = text[:40] + "..."
                values.append(text)
        lines.append("| " + " | ".join(values) + " |")

    lines.append("")

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main() -> int:
    parser = argparse.ArgumentParser(description="RAG 检索评估（Hit@K / MRR@K / Recall@K）")
    parser.add_argument("--dataset", default=DEFAULT_DATASET, help=f"评估集路径，默认：{DEFAULT_DATASET}")
    parser.add_argument("--top-k", type=int, default=20, help="评估时使用的最大 K 值")
    parser.add_argument("--ks", type=str, default=",".join(str(k) for k in DEFAULT_KS), help=f"要计算的 K 值列表")
    parser.add_argument("--load-documents", action="store_true", help="先执行知识库增量入库")
    parser.add_argument("--mode", choices=["hybrid", "vector", "bm25"], default="hybrid", help="检索模式")
    parser.add_argument("--no-rerank", action="store_true", help="跳过 Rerank")

    # 实验参数（显式控制各阶段）
    retrieval_cfg = rag_conf.get("retrieval", {}) or {}
    score_guard_cfg = rag_conf.get("score_guard", {}) or {}
    rerank_cfg = rag_conf.get("rerank", {}) or {}

    parser.add_argument("--vector-top-k", type=int, default=retrieval_cfg.get("vector_top_k", 20), help="向量召回条数")
    parser.add_argument("--bm25-top-k", type=int, default=retrieval_cfg.get("bm25_top_k", 20), help="BM25 召回条数")
    parser.add_argument("--fusion-top-k", type=int, default=retrieval_cfg.get("fusion_top_k", 30), help="融合后条数")
    parser.add_argument("--final-top-k", type=int, default=retrieval_cfg.get("final_top_k", 6), help="最终输出条数")
    parser.add_argument("--min-score", type=float, default=score_guard_cfg.get("min_score", rerank_cfg.get("min_score", 0.35)), help="ScoreGuard 最小分数")

    parser.add_argument("--output-prefix", default="retrieval_eval", help="报告文件名前缀")
    args = parser.parse_args()

    ks = tuple(int(k.strip()) for k in args.ks.split(",") if k.strip())

    print("=" * 60)
    print("  RAG 检索评估")
    print("=" * 60)

    per_sample, avg, config = run_evaluation(
        dataset_path=args.dataset,
        top_k=args.top_k,
        ks=ks,
        load_documents=args.load_documents,
        mode=args.mode,
        no_rerank=args.no_rerank,
        vector_top_k=args.vector_top_k,
        bm25_top_k=args.bm25_top_k,
        fusion_top_k=args.fusion_top_k,
        final_top_k=args.final_top_k,
        min_score=args.min_score,
    )

    if not per_sample:
        print("\n❌ 没有有效的评估样本。")
        return 1

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    reports_dir = Path(get_abs_path(REPORTS_DIR))
    csv_path = reports_dir / f"{args.output_prefix}_{timestamp}.csv"
    md_path = reports_dir / f"{args.output_prefix}_{timestamp}.md"

    write_csv_report(per_sample, avg, config, str(csv_path))
    write_markdown_report(per_sample, avg, config, ks, str(md_path))

    print("\n" + "=" * 60)
    print("  评估结果汇总")
    print("=" * 60)
    print(f"样本数：{len(per_sample)}")
    for key, value in sorted(avg.items()):
        print(f"  {key:<15s}: {value:.4f}")
    print(f"\nCSV 报告：{csv_path}")
    print(f"MD  报告：{md_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
