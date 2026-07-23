"""记忆处理策略函数集合模块。

本模块提供一组小而纯粹的辅助函数，用于在「记忆候选」进入数据库之前
做一系列规范化、过滤、过期策略与去重处理。这些函数本身不做任何 IO，
是纯逻辑函数，方便单元测试。

主要策略函数：

* :func:`normalize_text` —— 文本空白归一化（任何空白都压缩成单个空格）；
* :func:`should_store_candidate` —— 噪声词 / 过短 / 低置信度 过滤；
* :func:`apply_retention_policy` —— 对具有时效性的记忆（如 trip_history、含
  「这次/最近」等词）设置 180 天的过期时间，同时把置信度裁剪到 [0, 1]；
* :func:`compact_candidates` —— 把若干候选做 归一化 → 过滤 → 去重 的流水线处理，
  是存储前的最后一道合并工序。
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Iterable

from memory.types import MemoryCandidate, MemoryLifecycle

# -------------- 噪声词白名单：出现这些整句内容直接丢弃 --------------
# 这类词属于日常对话客套话，没有任何长期记忆价值
GENERIC_NOISE_MARKERS = (
    "谢谢",
    "好的",
    "明白",
    "可以",
    "行",
    "没问题",
    "懂了",
)

# -------------- 临时记忆标记：出现这些词就给该记忆加过期时间 --------------
# 「这次」「最近」等词语表示这条信息只在短时间内有效，长期保存意义不大
TEMPORARY_MARKERS = (
    "这次",
    "本次",
    "这趟",
    "这回",
    "这段时间",
    "最近",
)

SENSITIVE_MARKERS = (
    "身份证",
    "身份证号",
    "银行卡",
    "手机号",
    "电话号码",
    "电话",
    "密码",
    "验证码",
    "token",
    "api key",
    "API Key",
    "密钥",
)

CONFIRM_REQUIRED_TYPES = {"profile"}
CONFIRM_CONFIDENCE_THRESHOLD = 0.85


def _utc_now() -> datetime:
    """获取当前带 UTC 时区的 ``datetime`` 对象（内部工具函数）。"""
    return datetime.now(timezone.utc)


def build_memory_key(candidate: MemoryCandidate) -> str:
    """生成稳定的记忆键，用于去重、治理和后续编辑定位。"""
    return "|".join((candidate.type, candidate.scope, normalize_text(candidate.content).lower()))


def normalize_text(text: str) -> str:
    """把文本里的所有空白符压缩成单个空格，并去掉首尾空白。

    实现原理非常简洁：
    ``text.strip().split()`` 会按任意空白（空格、Tab、换行、连续空格）把文本切开，
    然后 ``" ".join(...)`` 再用单个空格把它们拼起来。

    例子::

        normalize_text("  用户   喜欢  爬山\\n带小孩  ")
        # -> "用户 喜欢 爬山 带小孩"

    :param text: 原始文本。
    :return: 空白归一化后的干净文本。
    """
    return " ".join(text.strip().split())


def should_store_candidate(candidate: MemoryCandidate) -> bool:
    """判断一条候选记忆是否值得被持久化存储。

    判定规则（任一命中就丢弃）：

    1. 内容长度 < 4 个字符 → 信息量太少，直接丢弃；
    2. 内容整句属于 ``GENERIC_NOISE_MARKERS``（「谢谢」「好的」等客套话）→ 丢弃；
    3. ``confidence < 0.55`` → 置信度不足，误报概率较高 → 丢弃。

    :param candidate: 待判定的候选记忆。
    :return: ``True`` 表示应该保存，``False`` 表示应该丢弃。
    """
    content = normalize_text(candidate.content)
    # 规则 1：过短的内容
    if len(content) < 4:
        return False

    # 规则 2：噪声客套词
    if content in GENERIC_NOISE_MARKERS:
        return False

    # 规则 3：置信度阈值
    return candidate.confidence >= 0.55


def _infer_lifecycle(candidate: MemoryCandidate) -> MemoryLifecycle:
    """根据类型、作用域和内容推断记忆生命周期。"""
    content = normalize_text(candidate.content)
    if candidate.scope == "trip" or candidate.type in {"trip_history", "episodic"}:
        return "single_trip"
    if any(marker in content for marker in TEMPORARY_MARKERS):
        return "temporary"
    return "long_term"


def apply_write_policy(candidate: MemoryCandidate) -> MemoryCandidate | None:
    """决定候选记忆的写入方式。

    - 敏感信息：不落库。
    - 置信度不足的画像类信息：落库但暂停使用，等待用户确认。
    - 其他高置信度低风险信息：自动写入并参与检索。
    """
    content = normalize_text(candidate.content)
    if any(marker in content for marker in SENSITIVE_MARKERS):
        return None

    write_policy = "auto"
    status = "active"
    if candidate.type in CONFIRM_REQUIRED_TYPES and candidate.confidence < CONFIRM_CONFIDENCE_THRESHOLD:
        write_policy = "confirm"
        status = "paused"

    return MemoryCandidate(
        type=candidate.type,
        scope=candidate.scope,
        content=content,
        confidence=candidate.confidence,
        source=candidate.source,
        expires_at=candidate.expires_at,
        memory_key=candidate.memory_key or build_memory_key(candidate),
        status=status,
        lifecycle=candidate.lifecycle,
        write_policy=write_policy,
        metadata={**candidate.metadata, "governance": write_policy},
    )


def apply_retention_policy(candidate: MemoryCandidate) -> MemoryCandidate:
    """对候选记忆应用「保留策略」：设置过期时间 + 归一化置信度。

    **过期策略**（重点）：

    当 ``expires_at`` 还没有被设置（``None``）时，满足以下 **任一条件** 就会
    自动设置一个 **180 天后** 的过期时间：

    1. 记忆类型是 ``trip_history``（旅行经历天然有时效性，1 年前的去过哪参考意义低）；
    2. 记忆内容中包含 ``TEMPORARY_MARKERS`` 中的任意一个词（「这次」「最近」等，
       这些明显只对当前/近期的出行有价值）。

    此外还会把 ``confidence`` 用 ``min(max(x, 0), 1)`` 裁剪到 [0, 1] 区间，
    防止脏数据导致后续打分时出现异常。

    :param candidate: 原始候选记忆。
    :return: 应用策略后的新候选记忆（注意 :class:`MemoryCandidate` 是 frozen dataclass，
             无法 in-place 修改，所以一定是返回一个新对象）。
    """
    content = normalize_text(candidate.content)
    expires_at = candidate.expires_at
    lifecycle = _infer_lifecycle(candidate)

    # 如果 expires_at 还是空，就根据类型或内容判断是否需要设置过期
    if expires_at is None and (
        candidate.type in {"trip_history", "episodic"}
        or any(marker in content for marker in TEMPORARY_MARKERS)
    ):
        # 当前 UTC 时间 + 180 天，格式化成标准字符串
        expires_at = (_utc_now() + timedelta(days=180)).strftime("%Y-%m-%dT%H:%M:%SZ")

    # 返回一个新的 MemoryCandidate（因为是 frozen，必须重新构造）
    return MemoryCandidate(
        type=candidate.type,
        scope=candidate.scope,
        content=content,
        # 置信度裁剪：小于 0 的变 0，大于 1 的变 1
        confidence=min(max(candidate.confidence, 0.0), 1.0),
        source=candidate.source,
        expires_at=expires_at,
        memory_key=candidate.memory_key or build_memory_key(candidate),
        status=candidate.status,
        lifecycle=lifecycle,
        write_policy=candidate.write_policy,
        metadata={**candidate.metadata, "lifecycle": lifecycle},
    )


def dedupe_candidate_key(candidate: MemoryCandidate) -> tuple[str, str, str]:
    """生成候选记忆的「去重键」。

    去重依据：**类型 + 作用域 + 归一化后的内容** 三者完全相同就认为是同一条记忆。
    只靠 content 去重会有问题（比如同样是「用户带小孩」，
    可能一条是 constraint 一条是 profile，应该分开保存）。

    :param candidate: 待计算去重键的候选记忆。
    :return: ``(type, scope, normalized_content)`` 三元组，可直接加入 set 做去重。
    """
    return (candidate.type, candidate.scope, normalize_text(candidate.content))


def compact_candidates(candidates: Iterable[MemoryCandidate]) -> list[MemoryCandidate]:
    """候选记忆的存储前总流水线：策略应用 → 过滤 → 去重。

    处理顺序（每步都按输入顺序遍历，保证结果稳定）：

    1. 对每条候选先调用 :func:`apply_retention_policy`（过期时间、置信度归一化）；
    2. 再调用 :func:`should_store_candidate`，丢弃不合格的；
    3. 计算去重键，**保留第一次出现** 的那条（后出现的重复项直接跳过）。

    :param candidates: 待处理的候选迭代器。
    :return: 去重、过滤、策略处理后的候选列表，顺序与输入一致。
    """
    # 用 set 存已经见过的去重键，O(1) 判重
    seen: set[tuple[str, str, str]] = set()
    compacted: list[MemoryCandidate] = []

    for candidate in candidates:
        # 步骤 1：应用保留策略
        normalized = apply_retention_policy(candidate)
        # 步骤 2：应用写入策略；敏感信息会返回 None，直接跳过
        governed = apply_write_policy(normalized)
        if governed is None:
            continue
        # 步骤 3：是否值得保留
        if not should_store_candidate(governed):
            continue

        # 步骤 4：判重，保留首次出现的
        key = dedupe_candidate_key(governed)
        if key in seen:
            continue

        seen.add(key)
        compacted.append(governed)

    return compacted
