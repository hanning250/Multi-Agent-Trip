"""基于 JSON 文件的会话存储模块。

本模块实现 :class:`JsonConversationStore` 类：采用「**每个会话一个 JSON 文件**」
的极简存储方案，非常适合本地开发和中小流量场景。

文件路径约定：``{base_dir}/{safe_session_id}.json``，其中：

* ``base_dir`` 默认是 ``data/conversations``；
* ``safe_session_id`` 是把原始 session_id 里所有「非安全字符」
  （即非字母/数字/下划线/点/横杠）统一替换成下划线后得到的字符串，
  避免 session_id 里出现路径分隔符、空格、中文等导致文件系统报错或路径穿越攻击。

主要方法：

* :meth:`JsonConversationStore.get` —— 读取单个会话文件；
* :meth:`JsonConversationStore.save` —— 把完整会话对象覆盖写回 JSON 文件；
* :meth:`JsonConversationStore.append_messages` —— 追加若干条消息（常用入口）；
* :meth:`JsonConversationStore.list` —— 遍历目录下所有 JSON 文件生成会话摘要列表；
* :meth:`JsonConversationStore.delete` —— 删除单个会话文件。

额外的容错处理（重点）：

* 读写 JSON 使用 ``encoding="utf-8"``，确保中文不会乱码；
* ``json.dumps`` 使用 ``ensure_ascii=False`` + ``indent=2``，
  用文本编辑器打开 JSON 文件时人能直接阅读；
* :meth:`list` 方法在遍历每个文件时用 ``try/except`` 兜住
  ``OSError``（文件损坏、权限问题）、``json.JSONDecodeError``（JSON 格式不对）、
  ``KeyError`` / ``TypeError``（字段缺失或类型错误），—— 坏文件就跳过，
  不让一个坏数据拖垮整个列表页。
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import cast
from uuid import uuid4

from conversation.types import ConversationMessage, ConversationRecord, ConversationRole, ConversationSummary
from utils.path_tool import get_abs_path

# 会话文件默认存放目录（绝对路径）
DEFAULT_CONVERSATION_DIR = get_abs_path("data/conversations")
# 统一的 UTC 时间字符串格式，和 memory 模块保持一致
_UTC_FORMAT = "%Y-%m-%dT%H:%M:%SZ"

# -------------------- safe_session_id 的字符清洗正则 --------------------
# 反向字符集 [^...]：匹配「不在允许集合里」的所有字符
# 允许的字符：a-z A-Z 0-9 下划线 _ 点 . 横杠 -
# 任何其他字符（包括中文、空格、斜杠、反斜杠、星号等）全部替换成下划线 _
# 这是防止路径穿越/文件名非法的关键防御
_SAFE_SESSION_RE = re.compile(r"[^a-zA-Z0-9_.-]")


def _utc_now() -> str:
    """获取当前 UTC 时间并格式化为标准字符串（内部工具函数）。"""
    return datetime.now(timezone.utc).strftime(_UTC_FORMAT)


def _safe_session_id(session_id: str) -> str:
    """把任意 session_id 清洗成文件系统安全的字符串。

    清洗规则：
    1. 先 ``strip()`` 去掉首尾空白；
    2. 所有不匹配 ``[a-zA-Z0-9_.-]`` 的字符替换为下划线 ``_``。

    举例::

        _safe_session_id("my session/../../etc/passwd")
        # -> "my_session__________etc_passwd"    （路径穿越被彻底破坏）
        _safe_session_id("北京之行😀")
        # -> "________"  （中文和 emoji 都被替换成下划线，但不会报错）

    :param session_id: 原始会话 id，可能包含任意字符。
    :return: 文件系统安全的会话 id 字符串。
    """
    return _SAFE_SESSION_RE.sub("_", session_id.strip())


def _message_from_dict(data: dict[str, str]) -> ConversationMessage:
    """把一条 JSON dict 解析成 :class:`~conversation.types.ConversationMessage`。

    :param data: 单条消息的字典，包含字段 ``id`` / ``role`` / ``content`` / ``created_at``。
    :return: 结构化的消息对象。
    """
    return ConversationMessage(
        id=data["id"],
        # cast 用来告诉静态检查工具：这里的字符串一定是合法的 ConversationRole
        role=cast(ConversationRole, data["role"]),
        content=data["content"],
        created_at=data["created_at"],
    )


class JsonConversationStore:
    """「一个会话一个 JSON 文件」的存储实现。

    初始化时会自动 mkdir 创建 base_dir（如果不存在），
    不会因为目录缺失而报错。

    :param base_dir: 自定义会话文件根目录；为 ``None`` 则使用
                     :data:`DEFAULT_CONVERSATION_DIR`。
    """

    def __init__(self, base_dir: str | None = None):
        # 统一转成 Path 对象，后续路径拼接更方便
        self.base_dir = Path(base_dir or DEFAULT_CONVERSATION_DIR)
        # parents=True：父目录不存在也一并创建；exist_ok=True：已存在不报错
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def _conversation_path(self, session_id: str) -> Path:
        """根据 session_id 计算 JSON 文件的绝对路径（内部工具方法）。

        这里的关键是 session_id 必须先经过 :func:`_safe_session_id` 清洗，
        才能拼接到路径里，防止路径穿越攻击。

        :param session_id: 原始会话 id。
        :return: 对应的 JSON 文件 Path。
        """
        return self.base_dir / f"{_safe_session_id(session_id)}.json"

    def _record_from_dict(self, data: dict[str, object]) -> ConversationRecord:
        """把从 JSON 读出来的顶层字典还原成 :class:`~conversation.types.ConversationRecord`。

        有几个容错细节：
        - ``messages`` 字段用 ``data.get("messages", [])``，缺失时默认空列表；
        - 遍历时 ``if isinstance(message, dict)`` 检查，防止出现不是字典的脏元素；
        - ``title`` 如果缺失就回退到用 session_id 当标题。

        :param data: JSON 顶层字典。
        :return: 结构化的会话记录对象。
        """
        # 解析消息数组；不合法的元素直接过滤掉
        messages = [
            _message_from_dict(message)
            for message in data.get("messages", [])
            if isinstance(message, dict)
        ]
        return ConversationRecord(
            session_id=str(data["session_id"]),
            user_id=str(data["user_id"]),
            # 标题缺失时用 session_id 兜底
            title=str(data.get("title") or data["session_id"]),
            created_at=str(data["created_at"]),
            updated_at=str(data["updated_at"]),
            messages=messages,
        )

    def get(self, session_id: str, user_id: str) -> ConversationRecord | None:
        """读取单个会话记录。

        读取流程 & 安全校验：
        1. 计算文件路径并判断文件是否存在；不存在直接返回 ``None``。
        2. 读取 JSON 并解析成 :class:`ConversationRecord`。
        3. **权限校验**：对比解析出来的 ``record.user_id`` 和传入的 ``user_id``，
           如果不一致 → 返回 ``None``（防止越权读取他人会话）。

        :param session_id: 目标会话 id。
        :param user_id: 当前用户 id，用来做权限校验。
        :return: 完整会话对象；不存在/无权限时返回 ``None``。
        """
        path = self._conversation_path(session_id)
        if not path.exists():
            return None

        # 读取 JSON；encoding="utf-8" 确保中文不会乱码
        data = json.loads(path.read_text(encoding="utf-8"))
        record = self._record_from_dict(data)
        # 归属校验：只有会话的所属用户才能读取
        if record.user_id != user_id:
            return None
        return record

    def save(self, record: ConversationRecord) -> ConversationRecord:
        """把 :class:`ConversationRecord` 全量覆盖写回对应的 JSON 文件。

        写入细节：
        * ``asdict(record)``：把 dataclass 递归地转成普通字典；
        * ``ensure_ascii=False``：中文直接写中文，不转成 ``\\uXXXX`` 转义，可读性好；
        * ``indent=2``：用 2 空格缩进美化 JSON，方便人直接打开文件排查问题。

        :param record: 要保存的完整会话对象。
        :return: 同一个 record 对象（链式调用友好）。
        """
        path = self._conversation_path(record.session_id)
        path.write_text(
            json.dumps(asdict(record), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return record

    def append_messages(
        self,
        user_id: str,
        session_id: str,
        messages: list[tuple[ConversationRole, str]],
    ) -> ConversationRecord:
        """向指定会话追加若干条消息（最常用的写入入口）。

        处理步骤：
        1. 取得当前 UTC 时间 ``now`` 作为本轮新消息的时间戳和 updated_at。
        2. 调用 :meth:`get` 读取已有会话（可能不存在，返回 ``None``）。
        3. 构造「历史消息 + 本轮新消息」的新列表：
           - 旧消息照搬（如果有）；
           - 对 ``messages`` 里每条 (role, content)：content 会先 strip 后判断非空
             才真的追加，避免插入空消息；每条新消息自动分配 ``uuid4().hex`` id 和时间戳。
        4. 组装新的 :class:`ConversationRecord`：
           - 若是新会话 → created_at / updated_at 都是 now，title 用 session_id；
           - 若是已有会话 → created_at 保留原值，updated_at 刷新为 now，title 保持不变。
        5. 调用 :meth:`save` 写回磁盘。

        :param user_id: 所属用户 id。
        :param session_id: 会话 id。
        :param messages: 要追加的消息列表，每项是 ``(角色字符串, 内容字符串)``。
        :return: 追加完成后已落盘的完整 :class:`ConversationRecord`。
        """
        now = _utc_now()
        # 读已有会话（可能是 None，表示新建会话）
        existing = self.get(session_id=session_id, user_id=user_id)
        existing_messages = existing.messages if existing else []

        # 把本轮要追加的内容转成 ConversationMessage 对象，同时过滤掉空内容
        next_messages = [
            *existing_messages,
            *[
                ConversationMessage(
                    id=uuid4().hex,        # 每条消息分配一个随机 uuid 作为主键
                    role=role,
                    content=content,
                    created_at=now,        # 同一轮的消息共用同一个时间戳
                )
                for role, content in messages
                if content.strip()
            ],
        ]

        record = ConversationRecord(
            session_id=session_id,
            user_id=user_id,
            # 已有标题就沿用，否则用 session_id 做标题
            title=existing.title if existing else session_id,
            # created_at 只有首次创建时才设置，后续更新保持不变
            created_at=existing.created_at if existing else now,
            # updated_at 每次追加都刷新
            updated_at=now,
            messages=next_messages,
        )
        return self.save(record)

    def list(self, user_id: str) -> list[ConversationSummary]:
        """列出指定用户的所有会话摘要。

        执行流程：
        1. 用 ``self.base_dir.glob("*.json")`` 列出目录下所有 .json 文件；
        2. 逐个尝试读取并解析；解析报错的文件直接 ``continue`` 跳过
           （容错：单个坏文件不影响整体列表）；
        3. 对比 ``record.user_id == user_id``，不属于该用户的跳过；
        4. 转成轻量的 :class:`~conversation.types.ConversationSummary`；
        5. 最终按 ``updated_at`` 倒序返回（最新修改的会话在最上面）。

        「容错」部分（重点）—— try 里兜住 4 类常见异常：

        * ``OSError``：文件不存在、读权限不足、磁盘 IO 失败等；
        * ``json.JSONDecodeError``：JSON 文件格式损坏（半截写入、手改坏了）；
        * ``KeyError``：JSON 里缺了必填字段（比如没有 session_id）；
        * ``TypeError``：字段类型不对（比如 messages 不是数组）。

        :param user_id: 目标用户 id。
        :return: 会话摘要列表，按更新时间倒序。
        """
        summaries: list[ConversationSummary] = []
        # 遍历 base_dir 下的所有 .json 文件
        for path in self.base_dir.glob("*.json"):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                record = self._record_from_dict(data)
            except (OSError, json.JSONDecodeError, KeyError, TypeError):
                # 任何异常都静默跳过，避免拖垮列表接口
                continue

            # 只列出属于该用户的会话
            if record.user_id != user_id:
                continue

            summaries.append(
                ConversationSummary(
                    session_id=record.session_id,
                    user_id=record.user_id,
                    title=record.title,
                    created_at=record.created_at,
                    updated_at=record.updated_at,
                    # 摘要里只要消息条数，不需要把消息内容带过来
                    message_count=len(record.messages),
                )
            )

        # 按 updated_at 字符串倒序（因为格式是 ISO 式，按字符串比较等价于时间比较）
        summaries.sort(key=lambda item: item.updated_at, reverse=True)
        return summaries

    def delete(self, session_id: str, user_id: str) -> bool:
        """删除指定会话的 JSON 文件。

        删除前做两步存在性/权限校验：
        1. 先调用 :meth:`get` 读取一次会话；如果返回 ``None`` → 说明不存在或无权限，
           直接返回 ``False``；
        2. 再次判断文件是否存在（理论上 get 通过就一定存在，但多一层保护无坏处）；
        3. 最后调用 ``Path.unlink()`` 删除文件。

        :param session_id: 要删除的会话 id。
        :param user_id: 当前用户 id（做权限校验，防止删别人的会话）。
        :return: ``True`` 表示确实删除了；``False`` 表示不存在或无权限。
        """
        # get 方法内部已经做了 user_id 校验，顺便能判断文件是否存在
        record = self.get(session_id=session_id, user_id=user_id)
        if not record:
            return False

        path = self._conversation_path(session_id)
        if not path.exists():
            return False

        # unlink 即删除文件
        path.unlink()
        return True
