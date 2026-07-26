"""RAG 生成质量评估指标模块（第二阶段）。

用 Judge LLM + 提示词的方式评估 RAG 生成答案的质量，
不依赖 ragas 等重型框架，轻量可控，和项目现有 langchain 体系无缝衔接。

支持的指标：
    - faithfulness         忠实度：答案是否完全基于上下文，有无编造
    - answer_relevancy     相关性：答案是否真正回答了问题
    - context_precision    上下文精度：召回的上下文中有多少是有用的
    - context_recall       上下文召回：召回的上下文是否覆盖了答案依据
    - answer_correctness   答案正确率：答案覆盖了多少参考答案要点

设计原则：
    1. 每个指标都是独立函数，输入 question / answer / contexts，输出 0.0~1.0 分数
    2. 复用项目现有的 chat_model 作为 judge_llm，不引入额外依赖
    3. 提示词里明确要求输出 JSON 格式，便于解析，解析失败回退 0 分
    4. 所有指标函数签名统一，方便批量调用
"""

from __future__ import annotations

import json
import re
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.prompts import PromptTemplate


# ========== 提示词模板 ==========

FAITHFULNESS_PROMPT = """你是一个严格的事实核查员。请判断以下答案是否完全基于给定的上下文，有没有编造或无中生有。

问题：{question}

上下文（参考资料）：
{contexts}

答案：
{answer}

请从以下两个维度打分（每个 0~1 分，保留两位小数）：
1. statements_supported：答案中的每一条陈述是否都能在上下文中找到依据（1=完全有依据，0=全是编造）
2. no_contradiction：答案是否与上下文没有矛盾（1=完全一致，0=严重矛盾）

请严格按以下 JSON 格式输出，不要有任何多余文字：
{{
  "statements_supported": 0.xx,
  "no_contradiction": 0.xx,
  "score": 0.xx,
  "reason": "一句话说明理由"
}}
"""

ANSWER_RELEVANCY_PROMPT = """你是一个问答质量评估员。请判断以下答案是否真正回答了用户的问题。

问题：{question}

答案：
{answer}

请从以下两个维度打分（每个 0~1 分，保留两位小数）：
1. completeness：答案是否完整回答了问题的所有方面（1=非常完整，0=完全没回答）
2. directness：答案是否直接回应问题，没有跑题或答非所问（1=精准回应，0=完全跑题）

请严格按以下 JSON 格式输出，不要有任何多余文字：
{{
  "completeness": 0.xx,
  "directness": 0.xx,
  "score": 0.xx,
  "reason": "一句话说明理由"
}}
"""

CONTEXT_PRECISION_PROMPT = """你是一个检索质量评估员。请判断召回的上下文中，有多少内容对回答问题是真正有用的。

问题：{question}

召回的上下文（共 {num_contexts} 段）：
{contexts}

请计算：有多少比例的上下文片段对回答问题有直接帮助？

请严格按以下 JSON 格式输出，不要有任何多余文字：
{{
  "useful_count": 有用的片段数量（整数）,
  "total_count": {num_contexts},
  "score": 0.xx,
  "reason": "一句话说明哪些有用哪些没用"
}}
"""

CONTEXT_RECALL_PROMPT = """你是一个检索质量评估员。请判断召回的上下文是否覆盖了回答问题所需的全部依据。

问题：{question}

答案要点（回答这个问题应该覆盖的关键信息）：
{answer_points}

召回的上下文：
{contexts}

请评估：答案要点中有多少比例能在召回的上下文中找到依据？

请严格按以下 JSON 格式输出，不要有任何多余文字：
{{
  "covered_points": 被覆盖的要点数量（整数）,
  "total_points": {num_points},
  "score": 0.xx,
  "reason": "一句话说明哪些要点被覆盖了哪些没覆盖"
}}
"""


# ========== 辅助函数 ==========

def _format_contexts(contexts: list[str]) -> str:
    """把上下文列表格式化为带编号的文本。"""
    if not contexts:
        return "（无上下文）"
    lines = []
    for i, ctx in enumerate(contexts, start=1):
        lines.append(f"[{i}] {ctx}")
    return "\n\n".join(lines)


def _format_answer_points(answer_points: list[str]) -> str:
    """把答案要点列表格式化为带编号的文本。"""
    if not answer_points:
        return "（未提供）"
    lines = [f"{i}. {point}" for i, point in enumerate(answer_points, start=1)]
    return "\n".join(lines)


def _parse_json_score(response_text: str) -> dict[str, Any]:
    """从模型回复中解析 JSON，提取 score 字段。

    解析策略（从松到紧，只要能取出 score 就行）：
        1. 尝试直接 JSON 解析整段文本
        2. 尝试用正则提取 {...} 块
        3. 提取 "score": 后面的数字
        4. 都失败返回 {"score": 0.0, "raw": response_text}
    """
    text = response_text.strip()

    # 策略1：直接解析
    try:
        data = json.loads(text)
        if isinstance(data, dict) and "score" in data:
            try:
                data["score"] = float(data["score"])
            except (ValueError, TypeError):
                data["score"] = 0.0
            return data
    except json.JSONDecodeError:
        pass

    # 策略2：提取第一个 {...} 块
    match = re.search(r"\{[^{}]*\}", text, re.DOTALL)
    if match:
        try:
            data = json.loads(match.group(0))
            if isinstance(data, dict) and "score" in data:
                try:
                    data["score"] = float(data["score"])
                except (ValueError, TypeError):
                    data["score"] = 0.0
                return data
        except json.JSONDecodeError:
            pass

    # 策略3：提取 "score": 0.xx
    score_match = re.search(r'"score"\s*:\s*([0-9]*\.?[0-9]+)', text)
    if score_match:
        try:
            return {"score": float(score_match.group(1)), "raw": text}
        except ValueError:
            pass

    return {"score": 0.0, "raw": text, "parse_error": True}


def _call_judge(judge_llm: BaseChatModel, prompt_text: str, input_vars: dict[str, Any]) -> dict[str, Any]:
    """调用 judge_llm 并解析返回的 JSON 评分。"""
    prompt = PromptTemplate.from_template(prompt_text)
    chain = prompt | judge_llm
    response = chain.invoke(input_vars)
    response_text = response.content if hasattr(response, "content") else str(response)
    return _parse_json_score(response_text)


# ========== 指标函数 ==========

def faithfulness(
    question: str,
    answer: str,
    contexts: list[str],
    judge_llm: BaseChatModel,
) -> dict[str, Any]:
    """忠实度评估：答案是否完全基于上下文，有无编造。

    返回字典含 score（0.0~1.0）和详细维度。
    """
    result = _call_judge(judge_llm, FAITHFULNESS_PROMPT, {
        "question": question,
        "answer": answer,
        "contexts": _format_contexts(contexts),
    })
    result.setdefault("metric", "faithfulness")
    return result


def answer_relevancy(
    question: str,
    answer: str,
    contexts: list[str],
    judge_llm: BaseChatModel,
) -> dict[str, Any]:
    """答案相关性评估：答案是否真正回答了问题。

    返回字典含 score（0.0~1.0）和详细维度。
    """
    result = _call_judge(judge_llm, ANSWER_RELEVANCY_PROMPT, {
        "question": question,
        "answer": answer,
        "contexts": _format_contexts(contexts),
    })
    result.setdefault("metric", "answer_relevancy")
    return result


def context_precision(
    question: str,
    answer: str,
    contexts: list[str],
    judge_llm: BaseChatModel,
) -> dict[str, Any]:
    """上下文精度：召回的上下文中有多少是有用的。

    返回字典含 score（0.0~1.0）和详细维度。
    """
    result = _call_judge(judge_llm, CONTEXT_PRECISION_PROMPT, {
        "question": question,
        "answer": answer,
        "contexts": _format_contexts(contexts),
        "num_contexts": len(contexts),
    })
    result.setdefault("metric", "context_precision")
    return result


def context_recall(
    question: str,
    answer: str,
    contexts: list[str],
    answer_points: list[str],
    judge_llm: BaseChatModel,
) -> dict[str, Any]:
    """上下文召回：召回的上下文是否覆盖了答案要点。

    需要 answer_points（参考答案要点）才能评估。
    返回字典含 score（0.0~1.0）和详细维度。
    """
    if not answer_points:
        return {
            "metric": "context_recall",
            "score": 0.0,
            "reason": "未提供 answer_points，无法评估 context_recall",
            "skipped": True,
        }

    result = _call_judge(judge_llm, CONTEXT_RECALL_PROMPT, {
        "question": question,
        "answer": answer,
        "contexts": _format_contexts(contexts),
        "answer_points": _format_answer_points(answer_points),
        "num_points": len(answer_points),
    })
    result.setdefault("metric", "context_recall")
    return result


# ========== 批量评估 ==========

GENERATION_METRIC_NAMES = (
    "faithfulness",
    "answer_relevancy",
    "context_precision",
    "context_recall",
)


def compute_all_generation_metrics(
    question: str,
    answer: str,
    contexts: list[str],
    answer_points: list[str] | None = None,
    judge_llm: BaseChatModel | None = None,
    metrics: tuple[str, ...] = GENERATION_METRIC_NAMES,
) -> dict[str, dict[str, Any]]:
    """一次性计算所有生成质量指标。

    :param question:       用户问题
    :param answer:         模型生成的答案
    :param contexts:       召回的上下文列表
    :param answer_points:  参考答案要点（context_recall 需要）
    :param judge_llm:     打分用的大模型，不传则用全局 chat_model
    :param metrics:       要计算的指标名称列表
    :return:              { "faithfulness": {"score": ..., ...}, ... }
    """
    if judge_llm is None:
        from model.factory import chat_model
        judge_llm = chat_model

    if answer_points is None:
        answer_points = []

    results: dict[str, dict[str, Any]] = {}

    if "faithfulness" in metrics:
        results["faithfulness"] = faithfulness(question, answer, contexts, judge_llm)

    if "answer_relevancy" in metrics:
        results["answer_relevancy"] = answer_relevancy(question, answer, contexts, judge_llm)

    if "context_precision" in metrics:
        results["context_precision"] = context_precision(question, answer, contexts, judge_llm)

    if "context_recall" in metrics:
        results["context_recall"] = context_recall(
            question, answer, contexts, answer_points, judge_llm
        )

    return results


def scores_only(all_results: dict[str, dict[str, Any]]) -> dict[str, float]:
    """从完整结果中提取各指标的 score，便于批量写入报告。"""
    return {name: float(data.get("score", 0.0)) for name, data in all_results.items()}


def average_generation_metrics(results: list[dict[str, float]]) -> dict[str, float]:
    """对多条样本的生成指标做均值。"""
    if not results:
        return {}
    keys = results[0].keys()
    return {key: sum(r.get(key, 0.0) for r in results) / len(results) for key in keys}
