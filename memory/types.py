"""记忆模块的数据类型定义模块。

本模块集中定义整个记忆子系统会用到的 **类型别名** 和 **数据类（dataclass）**。
把类型定义单独放在一个文件里，好处是：

* 可以被 service / store / extractor / policy 等多个模块共同依赖，避免循环导入；
* 新增/修改字段时只需改一处；
* 数据类本身不带业务逻辑，职责非常单一，便于阅读和测试。

本文件提供：

* :data:`MemoryType`：记忆类型字面量（5 种）。
* :data:`MemoryScope`：记忆作用域字面量（4 种）。
* :class:`MemoryCandidate`：「提取阶段」的候选记忆（还没入库，没有 id / 时间戳）。
* :class:`MemoryRecord`：「存储阶段」的正式记忆（已经入库，含 id / 时间戳 / 过期时间）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, TypeAlias

# -------------- 类型别名：用 Literal 限制可选取值 --------------
# Literal 的好处：IDE 可以自动补全，mypy 等静态检查工具可以校验字符串是否合法

# 记忆类型：分别对应「偏好」「约束」「画像」「厌恶」「旅行经历」
# episodic 是治理层推荐命名，trip_history 保留给历史数据兼容。
MemoryType: TypeAlias = Literal[
    "preference",
    "constraint",
    "profile",
    "dislike",
    "trip_history",
    "episodic",
]

# 记忆状态：active 参与检索；paused 保留但不注入 Agent；archived 归档保留。
MemoryStatus: TypeAlias = Literal["active", "paused", "archived"]

# 记忆生命周期：long_term 长期有效；temporary 近期有效；single_trip 仅单次旅行有效。
MemoryLifecycle: TypeAlias = Literal["long_term", "temporary", "single_trip"]

# 写入策略：auto 自动可用；confirm 需要用户确认后再参与检索；skip 不落库。
MemoryWritePolicy: TypeAlias = Literal["auto", "confirm", "skip"]

# 记忆作用域（范围）：
# - global ：全局有效（比如用户画像）
# - travel ：所有旅游场景有效（比如普遍的旅游偏好）
# - city   ：按城市粒度有效（当前未使用，预留扩展）
# - trip   ：单次旅行内有效（往往带时效性，会被设置过期时间）
MemoryScope: TypeAlias = Literal["global", "travel", "city", "trip"]


@dataclass(frozen=True)
class MemoryRecord:
    """**已存储的** 记忆记录（数据库行对应的业务对象）。

    这个类对应 SQLite 里 ``memories`` 表的一整行，是已经正式落库、
    有唯一 id 和时间戳的成熟记忆对象。

    ``frozen=True`` 表示对象创建后不能修改——防止业务代码不小心改了
    数据库读出来的对象而产生意外副作用。需要改字段时请构造新的对象。

    :param id: 记忆主键（uuid4().hex，32 位十六进制字符串）。
    :param user_id: 归属用户 id。
    :param type: 记忆类型，取值见 :data:`MemoryType`。
    :param scope: 记忆作用域，取值见 :data:`MemoryScope`。
    :param content: 记忆内容（已做过空白归一化 + 第一人称改写的自然语言）。
    :param confidence: 置信度，0.0 ~ 1.0 之间，越高越可信。
    :param source: 记忆来源（目前固定为 ``"conversation"``，未来可扩展 ``"manual"`` 等）。
    :param created_at: 首次创建时间（UTC 字符串，格式 ``%Y-%m-%dT%H:%M:%SZ``）。
    :param updated_at: 最近更新时间（UTC 字符串）。
    :param expires_at: 过期时间（UTC 字符串）；``None`` 表示永不过期。
    """

    id: str
    user_id: str
    type: MemoryType
    scope: MemoryScope
    content: str
    confidence: float
    source: str
    created_at: str
    updated_at: str
    expires_at: str | None = None
    memory_key: str | None = None
    status: MemoryStatus = "active"
    lifecycle: MemoryLifecycle = "long_term"
    last_used_at: str | None = None
    write_policy: MemoryWritePolicy = "auto"
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class MemoryCandidate:
    """**待存储的** 记忆候选（还没入库，只有提取阶段的关键字段）。

    这个类表示：从用户消息中「刚提取出来、还没经过策略处理和落库」的记忆条目。
    相比 :class:`MemoryRecord`，它缺少 ``id``、``created_at``、``updated_at``、``user_id``
    这些由 store 在 upsert 时才分配的字段。

    典型流转路径::

        用户消息 → extractor → MemoryCandidate
                       ↓
              policy（归一化/过滤/过期/去重）
                       ↓
              store.upsert_candidate → MemoryRecord

    :param type: 记忆类型。
    :param scope: 记忆作用域。
    :param content: 记忆内容文本。
    :param confidence: 置信度（0.0~1.0）。
    :param source: 来源，默认 ``"conversation"``。
    :param expires_at: 可选的过期时间（UTC 字符串），默认为 ``None``。
    """

    type: MemoryType
    scope: MemoryScope
    content: str
    confidence: float
    source: str = "conversation"
    expires_at: str | None = None
    memory_key: str | None = None
    status: MemoryStatus = "active"
    lifecycle: MemoryLifecycle = "long_term"
    write_policy: MemoryWritePolicy = "auto"
    metadata: dict[str, Any] = field(default_factory=dict)
