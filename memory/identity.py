"""会话身份规范化模块。

本模块的职责是：把前端传来的（可能为空、可能是 ``None``、可能有前后空白的）
``user_id`` 和 ``session_id`` 做一层规范化，产出一个可靠的
:class:`ConversationIdentity` 数据对象。

规范化规则：

* ``user_id`` 为空 / ``None`` / 只有空格 → 使用默认值 ``"local-user"``；
* ``session_id`` 为空 / ``None`` / 只有空格 → 自动用 ``uuid4().hex`` 生成一个新的
  32 位十六进制会话 id。

除此之外，还提供了 ``thread_id`` 属性，它的格式是 ``"{user_id}:{session_id}"``，
可以作为 LangGraph 等 Agent 框架所需的 ``thread_id`` 参数。
"""

from __future__ import annotations

from dataclasses import dataclass
from uuid import uuid4

# 当前端没传 user_id 时使用的兜底本地用户 id
DEFAULT_LOCAL_USER_ID = "local-user"


@dataclass(frozen=True)
class ConversationIdentity:
    """会话身份数据类（不可变）。

    使用 ``frozen=True`` 把对象做成不可变的，好处是：可以安全地放进字典当 key、
    可以在集合里判重、跨线程传递不用担心被意外修改。

    :param user_id: 用户唯一标识（经过规范化后的非空字符串）。
    :param session_id: 会话唯一标识（经过规范化后的非空字符串）。
    """

    user_id: str
    session_id: str

    @property
    def thread_id(self) -> str:
        """LangGraph / 多线程 Agent 用的 ``thread_id``，格式为 ``用户id:会话id``。

        用冒号把两个维度拼接起来，能同时支持：

        * 同一个用户开多个 session（互不干扰）；
        * 不同用户的相同 session_id 也不会冲突。
        """
        return f"{self.user_id}:{self.session_id}"


def _normalize_user_id(user_id: str | None) -> str:
    """规范化 ``user_id``（内部工具函数）。

    规则：
    1. 若传入 ``None`` → 当作空字符串；
    2. ``.strip()`` 去掉首尾空白；
    3. 如果结果仍是空串 → 返回 :data:`DEFAULT_LOCAL_USER_ID`；
    4. 否则返回 strip 之后的结果。

    :param user_id: 原始 user_id，可能是 ``None``。
    :return: 非空的 user_id 字符串。
    """
    # 先把 None 转成空串，再 strip 去掉首尾空白
    normalized = (user_id or "").strip()
    # 如果 strip 后还是空，就用默认的本地用户 id
    return normalized or DEFAULT_LOCAL_USER_ID


def _normalize_session_id(session_id: str | None) -> str:
    """规范化 ``session_id``（内部工具函数）。

    规则与 user_id 类似，但当结果为空时 **不是** 用固定常量，而是用
    ``uuid4().hex`` 生成一个新的 32 位十六进制随机串——这样前端没传时也能
    自动开启一个全新的独立会话。

    :param session_id: 原始 session_id，可能是 ``None``。
    :return: 非空的 session_id 字符串。
    """
    normalized = (session_id or "").strip()
    # 空的话就自动生成一个新的会话 id
    return normalized or uuid4().hex


def resolve_conversation_identity(
    session_id: str | None,
    user_id: str | None = None,
) -> ConversationIdentity:
    """对外主入口：根据原始的 session_id / user_id 生成规范化的会话身份。

    使用示例::

        identity = resolve_conversation_identity(session_id=None, user_id=None)
        identity.user_id       # "local-user"
        identity.session_id    # 类似 "a1b2c3d4..." 的 uuid hex
        identity.thread_id     # "local-user:a1b2c3d4..."

    :param session_id: 前端传入的会话 id，可能为 ``None`` 或空。
    :param user_id: 前端传入的用户 id，可能为 ``None`` 或空（默认 ``None``）。
    :return: 规范化后的不可变 :class:`ConversationIdentity` 对象。
    """
    return ConversationIdentity(
        user_id=_normalize_user_id(user_id),
        session_id=_normalize_session_id(session_id),
    )
