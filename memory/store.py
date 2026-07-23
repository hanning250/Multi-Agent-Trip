"""基于 SQLite 的记忆持久化存储模块。

本模块实现了 :class:`SQLiteMemoryStore` 类，使用 Python 标准库 ``sqlite3`` 把用户记忆
长期保存在本地数据库文件中（默认路径 ``data/user_memory.sqlite3``）。

核心能力包括：

* 建表与索引：初始化时自动创建 ``memories`` 表以及针对 (user_id, updated_at)、
  (user_id, type, scope) 的索引，保证查询速度。
* 连接配置：每次连接时都会开启 **WAL 模式**（Write-Ahead Logging，提升并发读写性能）
  与外键约束，并把行工厂设为 ``sqlite3.Row``，方便通过列名访问数据。
* upsert：按 ``(user_id, type, scope, content)`` 四元组精确匹配；
  若命中已有记录，则合并置信度（取两者较大值）、保留更长的过期时间、更新时间戳；
  否则插入新记录。
* list_memories：按用户列出记忆，可选择是否只返回未过期条目。
* search_memories：这是「混合打分」搜索——综合考量 **文本相似度**（``SequenceMatcher``）、
  **置信度** 与 **时间衰减** 三个维度，加权求和后取 Top N。
* delete_memory / clear_user_memories：按记忆 id 删除单条，或按 user_id 清空全部。
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any
from uuid import uuid4

from memory.policy import build_memory_key, normalize_text
from memory.types import MemoryCandidate, MemoryRecord
from utils.path_tool import get_abs_path

# 默认数据库文件路径，通过 get_abs_path 解析成项目下的绝对路径
DEFAULT_MEMORY_DB_PATH = get_abs_path("data/user_memory.sqlite3")
# 统一的 UTC 时间字符串格式：年-月-日 T 时:分:秒 Z（Z 表示 UTC 时区）
_UTC_FORMAT = "%Y-%m-%dT%H:%M:%SZ"
_SCOPE_PRIORITY = {"trip": 4, "city": 3, "travel": 2, "global": 1}
_TYPE_PRIORITY = {"constraint": 5, "dislike": 4, "preference": 3, "profile": 2, "episodic": 1, "trip_history": 1}
_LIFECYCLE_PRIORITY = {"single_trip": 3, "temporary": 2, "long_term": 1}


def _encode_metadata(metadata: dict[str, Any] | None) -> str:
    """把治理元数据编码成稳定 JSON 文本。"""
    return json.dumps(metadata or {}, ensure_ascii=False, sort_keys=True)


def _decode_metadata(value: str | None) -> dict[str, Any]:
    """从 SQLite 文本字段恢复治理元数据；脏数据按空字典处理。"""
    if not value:
        return {}
    try:
        decoded = json.loads(value)
    except json.JSONDecodeError:
        return {}
    return decoded if isinstance(decoded, dict) else {}


def _utc_now() -> str:
    """获取当前 UTC 时间并格式化为标准字符串。

    :return: 形如 ``"2025-01-15T10:30:00Z"`` 的时间字符串。
    """
    return datetime.now(timezone.utc).strftime(_UTC_FORMAT)


def _parse_utc(value: str) -> datetime:
    """把 UTC 时间字符串反解析回带时区的 ``datetime`` 对象。

    :param value: 符合 ``_UTC_FORMAT`` 格式的时间字符串。
    :return: 带 ``timezone.utc`` 时区信息的 ``datetime``。
    """
    return datetime.strptime(value, _UTC_FORMAT).replace(tzinfo=timezone.utc)


class SQLiteMemoryStore:
    """使用 SQLite 做持久化的记忆存储。

    构造时若传入自定义 ``db_path`` 则使用该路径，否则使用项目默认路径。
    初始化过程中会自动创建父目录、建立表结构与索引（若不存在）。

    :param db_path: 可选的 SQLite 数据库文件路径。为 ``None`` 时使用默认值。
    """

    def __init__(self, db_path: str | None = None):
        # 把字符串路径转成 Path 对象，便于后续拼接、mkdir 等操作
        self.db_path = Path(db_path or DEFAULT_MEMORY_DB_PATH)
        # parents=True：如果父目录不存在则一并创建；exist_ok=True：目录已存在时不报错
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        # 确保表结构和索引已经存在（幂等方法，反复调用安全）
        self._ensure_schema()

    def _connect(self) -> sqlite3.Connection:
        """创建并返回一个配置良好的 SQLite 连接。

        每次方法内部需要执行 SQL 时都应通过本方法获取连接，而不是自己 ``sqlite3.connect``，
        以保证连接参数全局一致。配置说明：

        * ``timeout=30``：如果数据库被其他进程锁住，最长等待 30 秒再报错；
        * ``row_factory = sqlite3.Row``：查询结果行可以用 ``row["列名"]`` 访问，不必用下标；
        * ``PRAGMA foreign_keys = ON``：启用外键约束（本项目目前没定义外键，但保持好习惯）；
        * ``PRAGMA journal_mode = WAL``：开启 **WAL 预写日志模式**。相比默认的 DELETE 模式，
          WAL 可以让「读」和「写」并发进行（多线程下不会互相阻塞太久），显著提高吞吐。

        :return: 已配置好的 :class:`sqlite3.Connection` 对象。
        """
        connection = sqlite3.connect(str(self.db_path), timeout=30)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON;")
        connection.execute("PRAGMA journal_mode = WAL;")
        return connection

    def _ensure_optional_column(
        self,
        connection: sqlite3.Connection,
        existing_columns: set[str],
        column_name: str,
        column_definition: str,
    ) -> None:
        """为老数据库补充新增列，保持升级过程幂等。"""
        if column_name not in existing_columns:
            connection.execute(f"ALTER TABLE memories ADD COLUMN {column_name} {column_definition}")

    def _ensure_schema(self) -> None:
        """确保数据库表和索引已经存在（不存在就创建）。

        建表语句使用 ``CREATE TABLE IF NOT EXISTS``，即使表已经存在也不会抛错。
        一共建立 2 条索引：

        1. ``idx_memories_user_updated``：加速按用户列出记忆并按更新时间倒序的场景；
        2. ``idx_memories_user_type_scope``：加速 upsert 时按 (user, type, scope) 过滤匹配。
        """
        with self._connect() as connection:
            # 主表 memories：一条记忆就是一行
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS memories (
                    id TEXT PRIMARY KEY,             -- 记忆的唯一 id（uuid4 hex）
                    user_id TEXT NOT NULL,           -- 归属用户 id
                    type TEXT NOT NULL,              -- 记忆类型：preference/constraint/profile/dislike/trip_history
                    scope TEXT NOT NULL,             -- 记忆作用域：global/travel/city/trip
                    content TEXT NOT NULL,           -- 记忆内容（已归一化后的自然语言）
                    confidence REAL NOT NULL,        -- 置信度，0.0~1.0，越高越可信
                    source TEXT NOT NULL,            -- 来源，目前固定为 "conversation"
                    memory_key TEXT,                  -- 稳定记忆键，用于治理、去重和编辑定位
                    status TEXT NOT NULL DEFAULT 'active', -- active 参与检索；paused 暂停使用；archived 归档
                    lifecycle TEXT NOT NULL DEFAULT 'long_term', -- long_term/temporary/single_trip
                    last_used_at TEXT,                -- 最近一次被注入上下文的时间
                    write_policy TEXT NOT NULL DEFAULT 'auto', -- auto 自动使用；confirm 待用户确认
                    metadata TEXT NOT NULL DEFAULT '{}', -- JSON 格式治理元数据
                    created_at TEXT NOT NULL,        -- 创建时间（UTC 格式字符串）
                    updated_at TEXT NOT NULL,        -- 最近更新时间（UTC 格式字符串）
                    expires_at TEXT                  -- 过期时间（UTC 字符串），NULL 表示永不过期
                )
                """
            )
            existing_columns = {
                row["name"] for row in connection.execute("PRAGMA table_info(memories)").fetchall()
            }
            self._ensure_optional_column(connection, existing_columns, "memory_key", "TEXT")
            self._ensure_optional_column(connection, existing_columns, "status", "TEXT NOT NULL DEFAULT 'active'")
            self._ensure_optional_column(connection, existing_columns, "lifecycle", "TEXT NOT NULL DEFAULT 'long_term'")
            self._ensure_optional_column(connection, existing_columns, "last_used_at", "TEXT")
            self._ensure_optional_column(connection, existing_columns, "write_policy", "TEXT NOT NULL DEFAULT 'auto'")
            self._ensure_optional_column(connection, existing_columns, "metadata", "TEXT NOT NULL DEFAULT '{}'")
            # 索引 1：list_memories 时按用户过滤并按时间倒序
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_memories_user_updated ON memories(user_id, updated_at DESC)"
            )
            # 索引 2：upsert 时按 (user, type, scope) 快速定位候选
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_memories_user_type_scope ON memories(user_id, type, scope)"
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_memories_user_status ON memories(user_id, status, updated_at DESC)"
            )

    def _row_to_record(self, row: sqlite3.Row) -> MemoryRecord:
        """把 ``sqlite3.Row`` 转换成业务层使用的 :class:`MemoryRecord` 数据类。

        :param row: 来自 ``memories`` 表的一行结果。
        :return: 结构化的 :class:`MemoryRecord` 对象。
        """
        return MemoryRecord(
            id=row["id"],
            user_id=row["user_id"],
            type=row["type"],
            scope=row["scope"],
            content=row["content"],
            confidence=float(row["confidence"]),
            source=row["source"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            expires_at=row["expires_at"],
            memory_key=row["memory_key"],
            status=row["status"],
            lifecycle=row["lifecycle"],
            last_used_at=row["last_used_at"],
            write_policy=row["write_policy"],
            metadata=_decode_metadata(row["metadata"]),
        )

    def _find_exact_record(
        self,
        connection: sqlite3.Connection,
        user_id: str,
        candidate: MemoryCandidate,
    ) -> MemoryRecord | None:
        """按照 ``(user_id, type, scope, content)`` 精确查找一条已存在的记忆。

        匹配时 ``content`` 会先做 :func:`~memory.policy.normalize_text` 归一化（去多余空白），
        避免因空格不同而重复入库。如果有多条（理论上不会），只取 ``updated_at`` 最新的一条。

        :param connection: 已经建立的数据库连接（由调用方提供，便于事务管理）。
        :param user_id: 用户 id。
        :param candidate: 待匹配的候选记忆。
        :return: 命中则返回 :class:`MemoryRecord`，否则返回 ``None``。
        """
        cursor = connection.execute(
            """
            SELECT *
            FROM memories
            WHERE user_id = ? AND type = ? AND scope = ? AND content = ?
            ORDER BY updated_at DESC
            LIMIT 1
            """,
            (user_id, candidate.type, candidate.scope, normalize_text(candidate.content)),
        )
        row = cursor.fetchone()
        return self._row_to_record(row) if row else None

    def upsert_candidate(self, user_id: str, candidate: MemoryCandidate) -> MemoryRecord:
        """「不存在则插入、已存在则更新」的 upsert 逻辑。

        **合并规则**（重点）：

        1. 先对 ``candidate.content`` 做文本归一化，确保「用户喜欢爬山」和「用户  喜欢  爬山」
           被当作同一条记忆。
        2. 如果数据库中已存在完全相同的 (user_id, type, scope, content) 条目：
           - ``confidence`` 取 **两者较大值**（多次验证的记忆可信度更高）；
           - ``expires_at`` 优先采用 candidate 传入的值，否则沿用已有记录的（避免缩短有效期）；
           - ``updated_at`` 刷新为当前时间（说明用户又提到过一次）；
           - ``source`` 更新为本次候选的来源。
        3. 如果没有命中，就生成一个新的 uuid 作为 id，其他字段原样写入。

        :param user_id: 记忆归属的用户 id。
        :param candidate: 待入库的候选记忆。
        :return: 最终落库/更新的 :class:`MemoryRecord`（包含 id 与时间戳）。
        """
        normalized_content = normalize_text(candidate.content)
        memory_key = candidate.memory_key or build_memory_key(candidate)
        now = _utc_now()

        with self._connect() as connection:
            # 先尝试精确匹配已有记录
            existing = self._find_exact_record(connection, user_id, candidate)
            if existing:
                # ---------- 命中已有记录：执行 UPDATE ----------
                merged_confidence = max(existing.confidence, candidate.confidence)
                # 若 candidate 自带 expires_at 就用它，否则保留旧的（不主动缩短过期时间）
                expires_at = candidate.expires_at or existing.expires_at
                connection.execute(
                    """
                    UPDATE memories
                    SET confidence = ?, source = ?, updated_at = ?, expires_at = ?,
                        memory_key = ?, status = ?, lifecycle = ?, write_policy = ?, metadata = ?
                    WHERE id = ?
                    """,
                    (
                        merged_confidence,
                        candidate.source,
                        now,
                        expires_at,
                        memory_key,
                        candidate.status,
                        candidate.lifecycle,
                        candidate.write_policy,
                        _encode_metadata(candidate.metadata),
                        existing.id,
                    ),
                )
                # 返回合并后的完整对象（注意 created_at 保持原有创建时间）
                return MemoryRecord(
                    id=existing.id,
                    user_id=existing.user_id,
                    type=existing.type,
                    scope=existing.scope,
                    content=existing.content,
                    confidence=merged_confidence,
                    source=candidate.source,
                    created_at=existing.created_at,
                    updated_at=now,
                    expires_at=expires_at,
                    memory_key=memory_key,
                    status=candidate.status,
                    lifecycle=candidate.lifecycle,
                    last_used_at=existing.last_used_at,
                    write_policy=candidate.write_policy,
                    metadata=candidate.metadata,
                )

            # ---------- 未命中：执行 INSERT ----------
            record = MemoryRecord(
                id=uuid4().hex,          # 生成 32 位十六进制的 uuid 作为主键
                user_id=user_id,
                type=candidate.type,
                scope=candidate.scope,
                content=normalized_content,
                confidence=candidate.confidence,
                source=candidate.source,
                created_at=now,
                updated_at=now,
                expires_at=candidate.expires_at,
                memory_key=memory_key,
                status=candidate.status,
                lifecycle=candidate.lifecycle,
                last_used_at=None,
                write_policy=candidate.write_policy,
                metadata=candidate.metadata,
            )
            connection.execute(
                """
                INSERT INTO memories (
                    id, user_id, type, scope, content,
                    confidence, source, memory_key, status, lifecycle, last_used_at, write_policy, metadata,
                    created_at, updated_at, expires_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.id,
                    record.user_id,
                    record.type,
                    record.scope,
                    record.content,
                    record.confidence,
                    record.source,
                    record.memory_key,
                    record.status,
                    record.lifecycle,
                    record.last_used_at,
                    record.write_policy,
                    _encode_metadata(record.metadata),
                    record.created_at,
                    record.updated_at,
                    record.expires_at,
                ),
            )
            return record

    def list_memories(
        self,
        user_id: str,
        limit: int | None = None,
        active_only: bool = True,
    ) -> list[MemoryRecord]:
        """列出指定用户的记忆记录。

        :param user_id: 用户 id。
        :param limit: 最多返回多少条；为 ``None`` 则返回全部。
        :param active_only: 是否只返回 **未过期** 的记忆（默认 ``True``）。
                            判定条件：``expires_at`` 为 ``NULL``（永不过期）
                            或 ``expires_at > 当前时间``。
        :return: 按 ``updated_at`` 倒序排列的记忆列表。
        """
        now = _utc_now()
        query = "SELECT * FROM memories WHERE user_id = ?"
        params: list[Any] = [user_id]

        # active_only=True 时追加「未过期 + active 状态」过滤条件
        if active_only:
            query += " AND status = 'active' AND (expires_at IS NULL OR expires_at > ?)"
            params.append(now)

        query += " ORDER BY updated_at DESC"
        # 如果调用方指定了 limit，就追加 LIMIT 子句
        if limit is not None:
            query += " LIMIT ?"
            params.append(limit)

        with self._connect() as connection:
            rows = connection.execute(query, params).fetchall()
        return [self._row_to_record(row) for row in rows]

    def search_memories(
        self,
        user_id: str,
        query_text: str,
        limit: int = 5,
        active_only: bool = True,
    ) -> list[MemoryRecord]:
        """基于混合打分的记忆搜索。

        **打分公式**（重点）——对每一条记忆计算一个综合得分 ``score``：

        .. math::

            score = 0.55 \\times content\\_ratio
                  + 0.25 \\times confidence\\_score
                  + 0.20 \\times recency\\_score

        三个维度含义：

        1. ``content_ratio``（权重 0.55，最重要）：用 ``difflib.SequenceMatcher``
           计算 ``query_text`` 与记忆 ``content`` 的字符序列相似度，范围 0.0~1.0。
           这是「是否相关」的核心指标。
        2. ``confidence_score``（权重 0.25）：记忆自身的置信度，直接使用入库时写入的值，
           截断到 [0, 1] 区间。
        3. ``recency_score``（权重 0.20）：时间衰减因子，使用公式
           ``1 / (1 + age_days)``，其中 ``age_days`` 是距 ``updated_at`` 过去的天数。
           这样刚更新过的记忆 ``recency_score ≈ 1``；100 天前的 ≈ 0.01，自然被压低。

        最终先按 ``score`` 从高到低排序，分数相同则按 ``updated_at`` 新的优先。

        :param user_id: 用户 id。
        :param query_text: 用户当前的问题文本，用来与记忆内容做相似度匹配。
        :param limit: 最多返回多少条，默认 5。
        :param active_only: 是否只从「未过期」的记忆中搜索，默认 ``True``。
        :return: 综合得分 Top N 的记忆列表。
        """
        # 先对 query_text 做归一化，避免因空白差异影响相似度计算
        query_text = normalize_text(query_text)
        # 先把用户所有符合条件的记忆全部加载到内存（因为要做纯 Python 打分）
        records = self.list_memories(user_id=user_id, limit=None, active_only=active_only)
        if not records:
            return []

        now = datetime.now(timezone.utc)
        scored_records: list[tuple[float, int, int, int, MemoryRecord]] = []

        for record in records:
            # 维度 1：文本相似度（0.0~1.0）。注意 lower() 大小写不敏感比较
            content_ratio = SequenceMatcher(None, query_text.lower(), record.content.lower()).ratio() if query_text else 0.0
            # 维度 3 中间量：距上次更新经过了多少天（至少 0 天，防止出现负数）
            age_days = max((now - _parse_utc(record.updated_at)).total_seconds() / 86400.0, 0.0)
            # 维度 3：时间衰减分数；越新越接近 1，越老越接近 0
            recency_score = 1.0 / (1.0 + age_days)
            # 维度 2：置信度；用 min(max(..., 0), 1) 把值裁剪到 [0, 1] 区间，避免脏数据污染
            confidence_score = min(max(record.confidence, 0.0), 1.0)
            # 综合加权求和
            score = (0.55 * content_ratio) + (0.25 * confidence_score) + (0.20 * recency_score)
            type_priority = _TYPE_PRIORITY.get(record.type, 0)
            scope_priority = _SCOPE_PRIORITY.get(record.scope, 0)
            lifecycle_priority = _LIFECYCLE_PRIORITY.get(record.lifecycle, 0)
            scored_records.append((score, type_priority, scope_priority, lifecycle_priority, record))

        # 主排序键：score 降序；再按类型/作用域/生命周期治理优先级；最后按 updated_at 新的优先
        scored_records.sort(key=lambda item: (item[0], item[1], item[2], item[3], item[4].updated_at), reverse=True)
        # 取前 limit 条，并解包扔掉分数
        return [record for _, _, _, _, record in scored_records[:limit]]

    def mark_memories_used(self, memory_ids: list[str]) -> None:
        """标记记忆最近一次被用于上下文注入的时间。"""
        if not memory_ids:
            return

        now = _utc_now()
        placeholders = ",".join("?" for _ in memory_ids)
        with self._connect() as connection:
            connection.execute(
                f"UPDATE memories SET last_used_at = ? WHERE id IN ({placeholders})",
                [now, *memory_ids],
            )

    def update_memory(
        self,
        memory_id: str,
        *,
        content: str | None = None,
        confidence: float | None = None,
        status: str | None = None,
        lifecycle: str | None = None,
        expires_at: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> MemoryRecord | None:
        """编辑单条记忆的可治理字段。"""
        updates: list[str] = []
        params: list[Any] = []
        now = _utc_now()

        with self._connect() as connection:
            existing_row = connection.execute("SELECT * FROM memories WHERE id = ?", (memory_id,)).fetchone()
            if existing_row is None:
                return None
            existing_record = self._row_to_record(existing_row)

            if content is not None:
                normalized_content = normalize_text(content)
                updates.append("content = ?")
                params.append(normalized_content)
                updates.append("memory_key = ?")
                params.append(
                    "|".join((existing_record.type, existing_record.scope, normalized_content.lower()))
                )
            if confidence is not None:
                updates.append("confidence = ?")
                params.append(min(max(confidence, 0.0), 1.0))
            if status is not None:
                updates.append("status = ?")
                params.append(status)
            if lifecycle is not None:
                updates.append("lifecycle = ?")
                params.append(lifecycle)
            if expires_at is not None:
                updates.append("expires_at = ?")
                params.append(expires_at or None)
            if metadata is not None:
                updates.append("metadata = ?")
                params.append(_encode_metadata(metadata))

            if not updates:
                return existing_record

            updates.append("updated_at = ?")
            params.append(now)
            params.append(memory_id)

            connection.execute(
                f"UPDATE memories SET {', '.join(updates)} WHERE id = ?",
                params,
            )
            row = connection.execute("SELECT * FROM memories WHERE id = ?", (memory_id,)).fetchone()
        return self._row_to_record(row) if row else None

    def delete_memory(self, memory_id: str) -> bool:
        """按记忆 id 删除单条记录。

        :param memory_id: 记忆主键 ``id``。
        :return: ``True`` 表示确实删除了一行；``False`` 表示 id 不存在。
        """
        with self._connect() as connection:
            cursor = connection.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
            # rowcount 是本次 DELETE 实际影响的行数
            return cursor.rowcount > 0

    def clear_user_memories(self, user_id: str) -> int:
        """清空指定用户的全部记忆。

        :param user_id: 用户 id。
        :return: 实际删除的行数。
        """
        with self._connect() as connection:
            cursor = connection.execute("DELETE FROM memories WHERE user_id = ?", (user_id,))
            return cursor.rowcount
