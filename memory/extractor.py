"""基于规则的记忆候选提取器模块。

本模块实现了从用户原始聊天消息中「抽取记忆候选」的能力。整体思路是一个经典的
「规则 + 关键词匹配」流水线：

1. **分句**：按常见的中文/英文标点（句号、感叹号、问号、分号、逗号、换行等）
   把一段长消息切分成多个短句；
2. **过滤**：跳过明显的问句（含「吗？怎么？」等）和长度过短的噪声；
3. **分类**：对每个句子依次检查是否命中 5 组关键词标记（不喜欢类 / 约束类 /
   画像类 / 历史类 / 偏好类），命中后产出对应类型的
   :class:`~memory.types.MemoryCandidate`；
4. **合并去重**：最后调用 :func:`~memory.policy.compact_candidates` 做归一化、
   过期策略应用与去重。

这个设计不依赖 LLM，纯粹用 Python 标准库实现，速度快、可预测性强，
适合作为记忆抽取的第一版方案。后续如果准确率不足，可替换为 LLM 抽取。
"""

from __future__ import annotations

import re
from memory.policy import compact_candidates, normalize_text
from memory.types import MemoryCandidate

# -------------------- 分句正则：按标点断句 --------------------
# 匹配任意一个：。 ！ ？ ! ? ； ； ， , \n
# 用这些字符作为分隔符，把长句切分成一个个片段
_SENTENCE_SPLIT_RE = re.compile(r"[。！？!?；;，,\n]+")

# -------------------- 5 组记忆分类关键词 --------------------
# 命中哪组关键词，就把句子归类为对应的 MemoryType，并赋予默认的置信度

# 「不喜欢 / 厌恶」类关键词
_DISLIKE_MARKERS = ("不喜欢", "不要", "别", "讨厌", "避免", "不想")
# 「喜欢 / 偏好」类关键词
_PREFERENCE_MARKERS = ("更喜欢", "喜欢", "偏好", "希望", "想要", "倾向")
# 「出行约束」类关键词：预算、同行人、节奏要求等
_CONSTRAINT_MARKERS = (
    "预算",
    "带老人",
    "带小孩",
    "带孩子",
    "时间有限",
    "时间比较紧",
    "慢节奏",
    "别太赶",
    "不要太赶",
    "轻松一点",
    "舒适一点",
)
# 「用户画像 / 长期情况」类关键词：个人习惯、常住地、身份等
_PROFILE_MARKERS = ("我一般", "我通常", "我平时", "我经常", "我从", "我住在", "我是")
# 「历史旅行经历」类关键词
_HISTORY_MARKERS = ("上次", "之前去过", "去过", "玩过", "曾经去过", "已经去过")
# 「问句提示词」：出现这些通常是用户在提问，而不是在陈述信息
_QUESTION_HINTS = ("吗", "？", "?", "能不能", "可以吗", "怎么", "为什么")


def _split_sentences(text: str) -> list[str]:
    """按标点把一段文本切分成一个个短句。

    切分流程：
    1. 用 ``_SENTENCE_SPLIT_RE`` 正则按标点切开，得到若干片段；
    2. 对每个片段使用 ``strip()`` 去掉首尾空白和残留的标点字符；
    3. 过滤掉空字符串。

    例子::

        _split_sentences("我平时喜欢爬山。不要太赶的行程？上次去过北京")
        # -> ["我平时喜欢爬山", "不要太赶的行程", "上次去过北京"]

    :param text: 原始输入文本（通常是用户的整条消息）。
    :return: 非空短句组成的列表。
    """
    # split 后对每个片段 strip 掉空格、制表、换行，以及中英文标点
    pieces = [segment.strip(" \t\r\n，,。！？!?；;") for segment in _SENTENCE_SPLIT_RE.split(text)]
    # 丢掉空字符串片段
    return [piece for piece in pieces if piece]


def _looks_like_question(sentence: str) -> bool:
    """判断一个句子是否像「问句」，是问句就不应该被当作记忆保存。

    实现方式很简单：只要句子里包含任意一个 ``_QUESTION_HINTS`` 中的关键词，
    就判定为问句。

    :param sentence: 待判断的句子。
    :return: ``True`` 表示看起来是问句，不做记忆抽取。
    """
    return any(hint in sentence for hint in _QUESTION_HINTS)


def _to_user_facing_sentence(sentence: str) -> str:
    """把第一人称（我/我们）改写为第三人称「用户」，方便在 LLM 系统提示词中呈现。

    改写规则：

    * 以 ``"我"`` 开头 → 把第一个字换成 ``"用户"``；
    * 以 ``"我们"`` 开头 → 把前两个字换成 ``"用户"``；
    * 其他情况 → 直接在句首加上 ``"用户"`` 前缀。

    例子::

        _to_user_facing_sentence("我平时喜欢爬山")  # "用户平时喜欢爬山"
        _to_user_facing_sentence("我们带小孩出行")   # "用户带小孩出行"
        _to_user_facing_sentence("预算5000以内")     # "用户预算5000以内"

    :param sentence: 原始陈述句（第一人称）。
    :return: 改写后的第三人称描述。
    """
    cleaned = normalize_text(sentence)
    if cleaned.startswith("我"):
        return "用户" + cleaned[1:]
    if cleaned.startswith("我们"):
        return "用户" + cleaned[2:]
    return f"用户{cleaned}"


def _classify_sentence(sentence: str) -> MemoryCandidate | None:
    """对单个句子做分类，返回可能的 :class:`MemoryCandidate`；若不是记忆则返回 ``None``。

    **判定顺序与优先级**（非常重要）：

    一个句子可能同时多组关键词（比如「我平时不喜欢人多」既有 ``我平时`` 也有 ``不喜欢``）。
    我们采用 **先到先得** 的固定顺序：
    ``dislike → constraint → profile → trip_history → preference``。
    这样 dislike 的语义更强，不会被错误归类成 preference。

    每个类型对应的默认置信度不同，反应了规则的准确率：

    * dislike（0.92）和 preference（0.90）→ 关键词非常明确；
    * constraint（0.88）→ 也比较具体；
    * profile（0.83）→ 有时候 "我是..." 后面会接非画像内容；
    * trip_history（0.78）→ "去过" 有时只是假设，不一定是真实经历。

    :param sentence: 待分类的单个句子。
    :return: 命中规则则返回 ``MemoryCandidate``，否则返回 ``None``。
    """
    # 第一步：问句直接丢弃
    if _looks_like_question(sentence):
        return None

    # 把 5 组 marker 合并起来，用来判断短句子里是否至少有一个关键词
    memory_markers = (
        *_DISLIKE_MARKERS,
        *_PREFERENCE_MARKERS,
        *_CONSTRAINT_MARKERS,
        *_PROFILE_MARKERS,
        *_HISTORY_MARKERS,
    )
    has_memory_marker = any(marker in sentence for marker in memory_markers)

    # 第二步：长度阈值过滤
    # - 少于 4 个字符 → 太短，信息量不够；
    # - 少于 6 个字符 且 没有任何关键词标记 → 很可能是噪声
    if len(sentence) < 4 or (len(sentence) < 6 and not has_memory_marker):
        return None

    # 第三步：把第一人称改写成「用户...」形式
    content = _to_user_facing_sentence(sentence)

    # -------- 以下按优先级顺序依次匹配 --------
    # 1. 不喜欢 / 厌恶类
    if any(marker in sentence for marker in _DISLIKE_MARKERS):
        return MemoryCandidate(
            type="dislike",
            scope="travel",
            content=content,
            confidence=0.92,
            source="conversation",
        )

    # 2. 约束类（预算、带小孩等）
    if any(marker in sentence for marker in _CONSTRAINT_MARKERS):
        return MemoryCandidate(
            type="constraint",
            scope="travel",
            content=content,
            confidence=0.88,
            source="conversation",
        )

    # 3. 用户画像类（scope 是 global，因为跨旅游场景也有效）
    if any(marker in sentence for marker in _PROFILE_MARKERS):
        return MemoryCandidate(
            type="profile",
            scope="global",
            content=content,
            confidence=0.83,
            source="conversation",
        )

    # 4. 旅行历史类（scope = trip，具有时效性）
    if any(marker in sentence for marker in _HISTORY_MARKERS):
        return MemoryCandidate(
            type="trip_history",
            scope="trip",
            content=content,
            confidence=0.78,
            source="conversation",
        )

    # 5. 偏好类（最后兜底，因为 "喜欢" 容易跟其他类混）
    if any(marker in sentence for marker in _PREFERENCE_MARKERS):
        return MemoryCandidate(
            type="preference",
            scope="travel",
            content=content,
            confidence=0.9,
            source="conversation",
        )

    # 都没命中 → 返回 None
    return None


def extract_memory_candidates(user_message: str, assistant_message: str | None = None) -> list[MemoryCandidate]:
    """从一条用户消息中抽取记忆候选列表（对外主入口）。

    执行流程：
    1. 忽略 ``assistant_message``（当前版本未使用，保留做后续扩展，比如
       从助手的追问中反向提取信息）；
    2. 先 :func:`normalize_text` 归一化用户消息，然后 :func:`_split_sentences` 分句；
    3. 每个句子调用 :func:`_classify_sentence` 尝试分类；
    4. 过滤掉 ``None``（未命中的句子），然后交给
       :func:`~memory.policy.compact_candidates` 做最终的去重与策略合并。

    :param user_message: 用户这条消息的原始文本。
    :param assistant_message: 助手的回复文本（当前版本占位未用）。
    :return: 去重、归一化之后的记忆候选列表，可能为空列表。
    """
    # 当前版本只抽取用户消息本身；assistant_message 留作未来扩展
    del assistant_message

    # 先对整段文本归一化，再切分成短句
    sentences = _split_sentences(normalize_text(user_message))
    # 逐个句子分类，用列表推导收集所有候选
    candidates = [_classify_sentence(sentence) for sentence in sentences]
    # compact_candidates 内部会：apply_retention_policy → should_store_candidate → 去重
    return compact_candidates(candidate for candidate in candidates if candidate is not None)
