"""
上下文预算模块（Context Budget Module）

本模块负责在 RAG（检索增强生成）流程中对「参考资料上下文」做 token 预算管理，
防止拼接的参考资料过多，挤占 LLM 的上下文窗口，导致报错或输出质量下降。

设计决策（为什么不引入 tiktoken 做精确 token 计算）：
    1. 当前模型走第三方 OpenAI-compatible 代理（kkrich），模型内部 tokenizer 未必与 tiktoken 完全对齐
    2. 精确 tokenizer 会额外增加依赖，对初学者不友好
    3. 工程上只需要「保守估算 + 上限保护」即可，无需绝对精确

估算策略（轻量级混合方案）：
    - 英文近似：每 4 个字符 ≈ 1 个 token（英文单词平均 4~5 个字母）
    - 中文近似：每 1.5 个字符 ≈ 1 个 token（中文字符通常 1 个占 1~2 token，取保守值）
    - 混合文本：按字符类型分别统计后求和

典型使用方式：
    from rag.context_budget import estimate_tokens, build_context_with_budget
    docs = [...]                        # LangChain Document 列表
    context = build_context_with_budget(docs, max_context_tokens=12000)
"""

from typing import List, Tuple
from langchain_core.documents import Document


def _count_ascii_and_other(text: str) -> Tuple[int, int]:
    """
    统计一段文本中「ASCII 字符」和「非 ASCII 字符（主要是中文）」的数量

    为什么要分开统计：
        英文（ASCII 范围）和中文（非 ASCII 范围）的 token/字符 转换率差异很大，
        分开统计可以让估算结果更贴近真实 token 数。

    参数:
        text (str): 待统计的文本字符串

    返回:
        Tuple[int, int]: (ascii_count, other_count)
            - ascii_count: ASCII 字符数量（英文字母、数字、标点、空格等）
            - other_count: 非 ASCII 字符数量（主要是中文字符、日文假名等）
    """
    ascii_count = 0
    other_count = 0
    for ch in text:
        # ord() 返回字符的 Unicode 编码值
        # ASCII 范围是 0 ~ 127（含英文字母、数字、常用标点、空格、换行等）
        if ord(ch) < 128:
            ascii_count += 1
        else:
            other_count += 1
    return ascii_count, other_count


def estimate_tokens(text: str) -> int:
    """
    估算一段文本大约占用多少个 token（轻量级方案，非精确计算）

    换算规则：
        - ASCII 字符（英文为主）：4 个字符 ≈ 1 个 token
        - 非 ASCII 字符（中文为主）：1.5 个字符 ≈ 1 个 token
        - 最后向上取整（宁可多估，不能少估，保守安全）

    为什么不做精确计算：
        精确 tokenization 依赖模型对应的 tokenizer（如 tiktoken），
        但第三方代理模型未必与 tiktoken 完全对齐，且引入依赖对初学者不友好。
        这里用字符级换算足以做工程上的「预算上限保护」。

    参数:
        text (str): 待估算的文本

    返回:
        int: 估算的 token 数（≥ 0）
    """
    # 空文本直接返回 0，避免后续除法出问题
    if not text:
        return 0

    # 第一步：分别统计 ASCII 和非 ASCII 字符数量
    ascii_count, other_count = _count_ascii_and_other(text)

    # 第二步：按各自的转换率换算成 token 估算值
    # ascii_tokens = ascii字符数 / 4（例：400 个英文字符 ≈ 100 tokens）
    ascii_tokens = ascii_count / 4.0
    # other_tokens = 中文字符数 / 1.5（例：150 个中文字 ≈ 100 tokens）
    other_tokens = other_count / 1.5

    # 第三步：求和并向上取整，得到最终估算值
    # math.ceil 的作用：向上取整（例如 100.1 → 101），确保只多不少
    import math
    total_tokens = math.ceil(ascii_tokens + other_tokens)

    return total_tokens


def build_context_with_budget(
    docs: List[Document],
    max_context_tokens: int,
) -> Tuple[str, int, int]:
    """
    按照 token 预算把检索到的文档拼装成上下文文本（超出预算就停止追加）

    处理逻辑（贪心策略，按检索顺序依次追加）：
        1. 依次遍历每一条检索到的文档（通常已经按相似度排序，越靠前越相关）
        2. 把每一条文档格式化为「【参考资料N】...」的带序号字符串
        3. 先估算「拼接这条文档之后的总 token 数」，未超预算就追加
        4. 一旦加上下一条就会超过预算，立即停止（避免把最相关的前几条挤出去）
        5. 同时保留参考资料编号和 metadata，确保回答可解释性

    为什么按顺序追加（而不是等比裁剪每一条）：
        检索结果通常已经按「相似度从高到低」排好序，前几条资料相关性最高。
        优先保证高相关资料完整进入上下文，比所有资料都截断一半更有价值。

    参数:
        docs (List[Document]):      检索到的 LangChain Document 列表
        max_context_tokens (int):   上下文允许的最大 token 预算（例如 12000）

    返回:
        Tuple[str, int, int]: (context_text, used_tokens, included_count)
            - context_text (str):  拼接好的上下文文本（带参考资料编号和元数据）
            - used_tokens (int):   该上下文的估算 token 数
            - included_count (int):实际包含了多少条参考资料（便于调试/日志）
    """
    # 防御性编程：如果文档列表为空，直接返回空字符串
    if not docs:
        return "", 0, 0

    # 防御性编程：预算为 0 或负数时，也返回空（避免后面预算检查失效）
    if max_context_tokens <= 0:
        return "", 0, 0

    # 初始化拼接结果（上下文文本字符串）
    context = ""
    # 已使用的 token 估算值（累计）
    used_tokens = 0
    # 实际包含的参考资料数量
    included_count = 0
    # 参考资料序号计数器
    counter = 0

    # 按顺序遍历每一条检索到的文档
    for doc in docs:
        counter += 1

        # 先把当前文档格式化为一条带编号的参考资料
        # 格式与原有 rag_service.py 保持一致：【参考资料N】: 参考资料：xxx | 参考元数据：xxx
        doc_str = f"【参考资料{counter}】: 参考资料：{doc.page_content} | 参考元数据：{doc.metadata}\n"

        # 估算「这一条文档」占用的 token 数
        doc_tokens = estimate_tokens(doc_str)

        # 预算检查：如果「已用 token + 当前文档 token」没有超过上限，就追加
        if used_tokens + doc_tokens <= max_context_tokens:
            context += doc_str
            used_tokens += doc_tokens
            included_count += 1
        else:
            # 超过预算，立即跳出循环，不再尝试后续文档
            # （后续文档相似度更低，即便塞进去也不如前面的有价值）
            break

    return context, used_tokens, included_count
