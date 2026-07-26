"""RAG 生成质量评估脚本（第二阶段：Judge LLM 打分）。

用途：
    读取评估集，调用 RagSummarizeService 生成答案，
    用 Judge LLM 评估 faithfulness / answer_relevancy / context_precision / context_recall，
    输出 CSV + Markdown 报告。

运行方式：
    python eval/run_generation_eval.py
    python eval/run_generation_eval.py --dataset eval/datasets/rag_eval.jsonl
    python eval/run_generation_eval.py --metrics faithfulness,answer_relevancy
    python eval/run_generation_eval.py --load-documents
    python eval/run_generation_eval.py --limit 5     # 只跑前 N 条，快速验证

输出：
    eval/reports/generation_eval_YYYYMMDD_HHMMSS.csv   — 详细结果
    eval/reports/generation_eval_YYYYMMDD_HHMMSS.md    — 汇总报告

注意：
    每条样本要调 2~5 次 LLM（1 次生成 + 1~4 次打分），
    10 条样本大约调用 30~50 次 LLM，注意 token 成本。
    建议先用 --limit 3 快速验证，再跑完整集。

评估指标（Judge LLM 打分）：
    faithfulness         : 答案是否忠实于上下文，有无编造
    answer_relevancy     : 答案是否真正回答了问题
    context_precision    : 召回的上下文中有多少是有用的
    context_recall       : 召回的上下文是否覆盖了答案要点（需要 answer_points）
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from eval.generation_metrics import (  # noqa: E402
    compute_all_generation_metrics,
    scores_only,
    average_generation_metrics,
    GENERATION_METRIC_NAMES,
)
from eval.run_retrieval_eval import (  # noqa: E402
    load_eval_dataset,
    collect_experiment_config,
    write_csv_report as _write_csv_base,
)
from rag.rag_service import RagSummarizeService  # noqa: E402
from utils.config_handler import rag_conf  # noqa: E402
from utils.path_tool import get_abs_path  # noqa: E402

DEFAULT_DATASET = "eval/datasets/rag_eval.jsonl"
REPORTS_DIR = "eval/reports"


def run_generation_with_context(
    question: str,
    rag_service: RagSummarizeService,
) -> tuple[str, list[str]]:
    """调用 RAG 服务生成答案，同时获取真实使用的上下文。

    返回 (答案文本, 上下文列表)。

    关键修复：
        之前用 rag_service.hybrid_retriever.retrieve(query, top_k=top_k)，
        但 retrieve() 不接受 top_k 参数，导致 TypeError。
        现在改为：
            1. 先调 rag_service.retriever_docs(query) 获取检索到的文档
            2. 再调 rag_service.chain 生成答案（用相同的上下文）
            3. 确保生成和评估用同一份上下文，不会出现"答案用 A 上下文生成，评估却拿 B 上下文打分"的问题
    """
    # 步骤1：获取检索到的文档（这是生成答案实际用的上下文）
    docs = rag_service.retriever_docs(question)
    used_docs = docs

    # 步骤2：按线上 RAG 同一套预算规则拼上下文
    rag_config = rag_conf.get("rag", {}) or {}
    max_context_tokens = rag_config.get("max_context_tokens")
    if max_context_tokens is not None and max_context_tokens > 0:
        from rag.context_budget import build_context_with_budget
        context_text, _, included_count = build_context_with_budget(
            docs=docs,
            max_context_tokens=int(max_context_tokens),
        )
        used_docs = docs[:included_count]
    else:
        context_text = "".join(
            f"【参考资料{i}】: 参考资料：{doc.page_content} | 参考元数据：{doc.metadata}\n"
            for i, doc in enumerate(docs, start=1)
        )

    contexts = [doc.page_content for doc in used_docs]
    answer = rag_service.chain.invoke({
        "input": question,
        "context": context_text,
    })

    return answer, contexts


def run_evaluation(
    dataset_path: str,
    metrics: tuple[str, ...],
    load_documents: bool,
    limit: int | None,
    sleep_seconds: float,
) -> tuple[list[dict[str, Any]], dict[str, float], dict[str, Any]]:
    """执行完整的生成质量评估。"""
    print("初始化 RAG 服务...")
    rag = RagSummarizeService()

    if load_documents:
        print("加载知识库文档（增量入库）...")
        rag.vector_store.load_document()
        print("知识库加载完成。")

    print(f"加载评估集：{dataset_path}")
    samples = load_eval_dataset(dataset_path)

    if limit and limit < len(samples):
        samples = samples[:limit]
        print(f"限制样本数：{limit} 条")
    else:
        print(f"共 {len(samples)} 条评估样本。")

    print(f"评估指标（Judge LLM）：{', '.join(metrics)}")
    print(f"每条样本预计调用 LLM：1（生成） + {len(metrics)}（打分）= {1 + len(metrics)} 次")
    print(f"总计约 {len(samples) * (1 + len(metrics))} 次 LLM 调用\n")

    per_sample_results: list[dict[str, Any]] = []
    all_scores: list[dict[str, float]] = []
    total_time = 0.0

    for idx, sample in enumerate(samples, start=1):
        qid = sample.get("id", f"q{idx:03d}")
        question = sample.get("question", "")
        answer_points = sample.get("answer_points", [])

        if not question:
            print(f"[{qid}] 跳过（无 question 字段）")
            continue

        t0 = time.time()

        # 1. 生成答案 + 获取上下文
        print(f"[{idx:2d}/{len(samples)}] {qid}  生成答案中...", end="", flush=True)
        try:
            answer, contexts = run_generation_with_context(question, rag)
            answer_preview = answer[:50].replace("\n", " ")
            print(f" 完成（{len(contexts)} 段上下文）")
            print(f"       答案预览：{answer_preview}...")
        except Exception as e:
            print(f" 失败：{e}")
            answer = ""
            contexts = []
            row = {
                "id": qid,
                "question": question,
                "answer": "",
                "context_count": 0,
                "error": str(e),
            }
            for m in metrics:
                row[m] = 0.0
                row[f"{m}_reason"] = "生成失败"
            per_sample_results.append(row)
            all_scores.append({m: 0.0 for m in metrics})
            continue

        # 2. Judge LLM 打分
        print(f"       Judge LLM 打分中...", end="", flush=True)
        try:
            metric_results = compute_all_generation_metrics(
                question=question,
                answer=answer,
                contexts=contexts,
                answer_points=answer_points,
                metrics=metrics,
            )
            scores = scores_only(metric_results)
            print(f" faithfulness={scores.get('faithfulness', 0):.2f}  "
                  f"relevancy={scores.get('answer_relevancy', 0):.2f}")
        except Exception as e:
            print(f" 失败：{e}")
            scores = {m: 0.0 for m in metrics}
            metric_results = {}

        elapsed = time.time() - t0
        total_time += elapsed

        row = {
            "id": qid,
            "question": question,
            "answer": answer,
            "context_count": len(contexts),
            "elapsed_seconds": round(elapsed, 2),
        }
        for m in metrics:
            row[m] = round(scores.get(m, 0.0), 4)
            detail = metric_results.get(m, {})
            row[f"{m}_reason"] = detail.get("reason", "")

        per_sample_results.append(row)
        all_scores.append(scores)

        if sleep_seconds > 0 and idx < len(samples):
            time.sleep(sleep_seconds)

    avg = average_generation_metrics(all_scores)

    retrieval_cfg = rag_conf.get("retrieval", {}) or {}
    score_guard_cfg = rag_conf.get("score_guard", {}) or {}
    rerank_cfg = rag_conf.get("rerank", {}) or {}
    config = collect_experiment_config(
        top_k=rag_conf.get("rag", {}).get("top_k", 3),
        ks=(1, 3, 5),
        mode=retrieval_cfg.get("mode", "hybrid"),
        vector_top_k=retrieval_cfg.get("vector_top_k", 20),
        bm25_top_k=retrieval_cfg.get("bm25_top_k", 20),
        fusion_top_k=retrieval_cfg.get("fusion_top_k", 30),
        final_top_k=retrieval_cfg.get("final_top_k", 6),
        rerank_enabled=rerank_cfg.get("enabled", False),
        min_score=score_guard_cfg.get("min_score", rerank_cfg.get("min_score", 0.35)),
    )
    config["metrics"] = ", ".join(metrics)
    config["sample_count"] = len(per_sample_results)
    config["total_time_seconds"] = round(total_time, 1)
    config["llm_model"] = rag_conf.get("model_name", "unknown")
    config["evaluation_method"] = "Judge LLM（自定义提示词打分）"

    return per_sample_results, avg, config


def write_markdown_report(
    per_sample_results: list[dict[str, Any]],
    avg_metrics: dict[str, float],
    config: dict[str, Any],
    metrics: tuple[str, ...],
    report_path: str,
) -> None:
    """生成 Markdown 格式的生成质量评估报告。"""
    Path(report_path).parent.mkdir(parents=True, exist_ok=True)

    lines: list[str] = []
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    lines.append(f"# RAG 生成质量评估报告（Judge LLM）\n")
    lines.append(f"**生成时间**：{now}\n")

    lines.append("## 实验配置\n")
    lines.append("| 参数 | 值 |")
    lines.append("|------|----|")
    for key, value in config.items():
        lines.append(f"| {key} | {value} |")
    lines.append("")

    lines.append("## 整体指标\n")
    lines.append("| 指标 | 平均分 |")
    lines.append("|------|--------|")
    for key, value in sorted(avg_metrics.items()):
        lines.append(f"| {key} | {value:.4f} |")
    lines.append("")

    lines.append("## 逐条结果\n")
    display_cols = ["id"] + list(metrics) + ["context_count", "elapsed_seconds"]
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
                values.append(str(v))
        lines.append("| " + " | ".join(values) + " |")

    lines.append("")

    lines.append("## 详细结果\n")
    for row in per_sample_results:
        qid = row["id"]
        question = row.get("question", "")
        answer = row.get("answer", "")
        lines.append(f"### {qid}\n")
        lines.append(f"**问题**：{question}\n")
        lines.append(f"**答案**：\n\n{answer}\n")
        for m in metrics:
            score = row.get(m, 0.0)
            reason = row.get(f"{m}_reason", "")
            lines.append(f"- **{m}**：{score:.4f} — {reason}")
        lines.append("")

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main() -> int:
    parser = argparse.ArgumentParser(description="RAG 生成质量评估（Judge LLM 打分）")
    parser.add_argument("--dataset", default=DEFAULT_DATASET, help=f"评估集路径，默认：{DEFAULT_DATASET}")
    parser.add_argument("--metrics", type=str, default=",".join(GENERATION_METRIC_NAMES), help=f"要评估的指标，逗号分隔")
    parser.add_argument("--load-documents", action="store_true", help="先执行知识库增量入库")
    parser.add_argument("--limit", type=int, default=None, help="只跑前 N 条样本")
    parser.add_argument("--sleep", type=float, default=1.0, help="每条样本之间的等待秒数，默认 1.0")
    parser.add_argument("--output-prefix", default="generation_eval", help="报告文件名前缀")
    args = parser.parse_args()

    metrics = tuple(
        m.strip() for m in args.metrics.split(",")
        if m.strip() in GENERATION_METRIC_NAMES
    )
    if not metrics:
        print(f"❌ 没有有效的指标名称。可选：{', '.join(GENERATION_METRIC_NAMES)}")
        return 1

    print("=" * 60)
    print("  RAG 生成质量评估（Judge LLM）")
    print("=" * 60)

    per_sample, avg, config = run_evaluation(
        dataset_path=args.dataset,
        metrics=metrics,
        load_documents=args.load_documents,
        limit=args.limit,
        sleep_seconds=args.sleep,
    )

    if not per_sample:
        print("\n❌ 没有有效的评估结果。")
        return 1

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    reports_dir = Path(get_abs_path(REPORTS_DIR))
    csv_path = reports_dir / f"{args.output_prefix}_{timestamp}.csv"
    md_path = reports_dir / f"{args.output_prefix}_{timestamp}.md"

    _write_csv_base(per_sample, avg, config, str(csv_path))
    write_markdown_report(per_sample, avg, config, metrics, str(md_path))

    print("\n" + "=" * 60)
    print("  评估结果汇总")
    print("=" * 60)
    print(f"样本数：{len(per_sample)}")
    for key, value in sorted(avg.items()):
        print(f"  {key:<20s}: {value:.4f}")
    print(f"\nCSV 报告：{csv_path}")
    print(f"MD  报告：{md_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
