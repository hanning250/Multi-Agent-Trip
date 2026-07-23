"""
对话模块数据结构定义
====================

本模块使用 Python 的 dataclass（数据类）定义了对话系统中所有核心数据结构。

为什么使用 @dataclass？
    Python 原生的 class 如果只是用来装数据（没有太多方法），需要手动写 __init__、__repr__、__eq__ 等方法，
    而用 @dataclass 装饰器可以自动生成这些样板代码，代码更简洁、可读性更高。

为什么加上 frozen=True？
    @dataclass(frozen=True) 表示这是「不可变数据类」：
        - 实例创建完成后，不能再修改它的任何字段（类似 tuple）
    这样设计的好处：
        1. 线程安全：多线程环境下不用担心数据被意外修改
        2. 可哈希：可以把实例放到 set 里，或作为 dict 的 key 来使用
        3. 数据一致性：避免在传递过程中被误改，带来难以排查的 bug

本模块包含的数据结构：
    1. ConversationRole     : 角色类型（只能是 user 或 assistant）
    2. ConversationMessage  : 单条聊天消息
    3. ConversationRecord   : 整个对话会话记录（包含多条消息）
    4. ConversationSummary  : 对话摘要（仅包含列表页展示所需的最少字段）
"""

# 这个 import 是为了让 Python 3.7+ 支持在类型注解中使用「尚未定义的类」
# 例如在 ConversationRecord 的 messages 字段里使用 ConversationMessage，
# 即使 ConversationMessage 定义在后面也不会报错。
from __future__ import annotations

# 导入 dataclass 装饰器，用于简化数据类的定义
from dataclasses import dataclass
# 导入 Literal 类型，用于限定取值只能是某几个固定字面量中的一个
from typing import Literal


# ==================== 1. 角色类型定义 ====================
# ConversationRole 是一个「类型别名」，本质上就是 str，但加上类型限制：
# 只有 "user"（用户）和 "assistant"（AI 助手）两个合法值。
# 这不是一个运行时检查，而是给 IDE / 类型检查工具（如 mypy / pyright）看的，
# 用来在编码阶段就发现写错的角色名（例如不小心写成了 "User" 大写开头）。
ConversationRole = Literal["user", "assistant"]


# ==================== 2. 单条消息数据类 ====================
@dataclass(frozen=True)
class ConversationMessage:
    """
    单条聊天消息的数据结构。

    一次完整的对话由多条「消息」按时间顺序排列组成，
    每条消息记录了：谁发的、发了什么、什么时候发的。

    字段说明：
        id (str)             : 消息的唯一标识符（例如 UUID 字符串），
                               用于在数据库中唯一标识一条消息，方便后续删除/修改。
        role (ConversationRole): 消息发送者的角色，只能是：
                                   - "user"     : 用户发送的消息
                                   - "assistant": AI 助手回复的消息
        content (str)        : 消息的实际文本内容（例如用户说的话、AI 回复的话）。
        created_at (str)     : 消息创建时间，一般使用 ISO 格式字符串，
                               例如："2025-07-24T15:30:00+08:00"。
    """
    id: str
    role: ConversationRole
    content: str
    created_at: str


# ==================== 3. 完整会话记录数据类 ====================
@dataclass(frozen=True)
class ConversationRecord:
    """
    一次完整对话会话（Session）的完整记录。

    什么是「会话」？
        用户打开 App 发起一次新的对话，从第一条消息开始，
        到用户关闭对话为止，这整个过程就是一次「会话」。
        一个用户可以有多个历史会话。

    字段说明：
        session_id (str)                     : 会话的唯一标识符（例如 UUID）。
        user_id (str)                        : 会话所属用户的 ID，标识这是谁的对话。
        title (str)                          : 会话标题，通常由第一条消息或 AI 自动生成，
                                               用于在会话列表页展示，方便用户回忆内容。
        created_at (str)                     : 会话创建时间（用户发起第一条消息的时间）。
        updated_at (str)                     : 会话最近更新时间（有新消息进来就会更新），
                                               列表页通常按这个字段倒序排列。
        messages (list[ConversationMessage]) : 本会话下的所有聊天消息，按时间先后顺序排列。
                                               list 里的元素类型是 ConversationMessage。
    """
    session_id: str
    user_id: str
    title: str
    created_at: str
    updated_at: str
    messages: list[ConversationMessage]


# ==================== 4. 对话摘要数据类 ====================
@dataclass(frozen=True)
class ConversationSummary:
    """
    对话列表页使用的「会话摘要」信息。

    为什么不直接用 ConversationRecord？
        在「会话列表页」（展示用户所有历史会话的页面），我们并不需要加载每条会话的
        完整 messages 列表（可能几百上千条消息），那样太耗内存和数据库带宽了。
        因此设计一个「轻量版」的数据类，只包含列表展示所需的最少字段。

    字段说明：
        session_id (str)    : 会话的唯一标识符（点击列表项时，用它去加载完整 ConversationRecord）。
        user_id (str)       : 所属用户的 ID。
        title (str)         : 会话标题，直接在列表中展示。
        created_at (str)    : 会话创建时间。
        updated_at (str)    : 最近更新时间，用于排序和展示「几小时前更新」等相对时间。
        message_count (int) : 本会话共有多少条消息（可在列表页展示，给用户直观印象）。
    """
    session_id: str
    user_id: str
    title: str
    created_at: str
    updated_at: str
    message_count: int
