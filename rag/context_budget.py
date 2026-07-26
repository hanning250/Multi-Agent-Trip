"""上下文预算模块。"""

from typing import List, Tuple
from langchain_core.documents import Document


def _count_ascii_and_other(text: str) -> Tuple[int, int]:
    """统计文本中 ASCII 和非 ASCII 字符的数量。"""
    ascii_count = 0
    other_count = 0
    for ch in text:
        if ord(ch) < 128:
            ascii_count += 1
        else:
            other_count += 1
    return ascii_count, other_count


def estimate_tokens(text: str) -> int:
    """估算文本占用的 token 数（轻量级方案）。"""
    if not text:
        return 0

    ascii_count, other_count = _count_ascii_and_other(text)

    ascii_tokens = ascii_count / 4.0
    other_tokens = other_count / 1.5

    import math
    total_tokens = math.ceil(ascii_tokens + other_tokens)

    return total_tokens


def build_context_with_budget(
    docs: List[Document],
    max_context_tokens: int,
) -> Tuple[str, int, int]:
    """按照 token 预算把检索到的文档拼装成上下文文本。"""
    if not docs:
        return "", 0, 0

    if max_context_tokens <= 0:
        return "", 0, 0

    context = ""
    used_tokens = 0
    included_count = 0
    counter = 0

    for doc in docs:
        counter += 1

        doc_str = f"【参考资料{counter}】: 参考资料：{doc.page_content} | 参考元数据：{doc.metadata}\n"

        doc_tokens = estimate_tokens(doc_str)

        if used_tokens + doc_tokens <= max_context_tokens:
            context += doc_str
            used_tokens += doc_tokens
            included_count += 1
        else:
            break

    return context, used_tokens, included_count
