"""
RAG 文档注册表模块（Document Registry Module）

本模块使用 SQLite 维护一份「文档处理状态注册表」（rag_document_registry 表），
用来追踪每个知识库文件的入库记录，支持增量和幂等入库。

表结构（rag_document_registry）：
    - document_id      : 稳定文档 ID（基于 source_path 的 SHA-256 前缀，永久不变）
    - source_path      : 来源文件的绝对路径
    - content_hash     : 文件内容的 SHA-256 哈希（判断内容是否变化）
    - parser_version   : 文档解析器版本号（PDF/TXT 加载器版本）
    - chunking_version : 分片策略版本号（chunk_size/chunk_overlap/separators 共同决定）
    - embedding_model  : 使用的 embedding 模型名
    - embedding_version: embedding 模型版本号（目前固定 1.0）
    - chunk_count      : 本次处理写入 Chroma 的分片数量
    - status           : 状态：active / duplicate / failed / archived
    - duplicate_of     : 重复文档指向的 canonical document_id，仅 status=duplicate 时使用
    - created_at       : 首次入库时间（UTC）
    - updated_at       : 最近一次处理时间（UTC）

入库流程（供 vector_store.py 调用）：
    扫描文件
      → 计算 SHA-256(content_hash)
      → 查询 registry
      → 如果完全一致（内容 + 所有处理参数都一样）：跳过
      → 如果不同路径已有 active 等价内容：标记 duplicate，跳过重复向量入库
      → 如果内容或处理参数变化：
          1. 读取并重新切分
          2. 使用版本化 chunk_id 写入新分片
          3. 新分片写入成功后，删除同 document_id 下的旧版本分片
          4. 更新 registry
"""

from __future__ import annotations

import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from utils.path_tool import get_abs_path
from utils.config_handler import chroma_conf

# registry SQLite 数据库文件默认路径
# 优先读取 chroma.yml 中的 registry_db_path；若没有就使用默认值
_default_registry_path = chroma_conf.get(
    "registry_db_path", "data/rag_document_registry.sqlite3"
)
DEFAULT_REGISTRY_DB_PATH = get_abs_path(_default_registry_path)
# 统一的 UTC 时间字符串格式
_UTC_FORMAT = "%Y-%m-%dT%H:%M:%SZ"

# 解析器版本号：优先读 YAML，修改 PDF/TXT 加载逻辑时同步升级
PARSER_VERSION = str(chroma_conf.get("parser_version", "1.0"))
# embedding 版本号：优先读 YAML，更换 embedding 计算方式时同步升级
EMBEDDING_VERSION = str(chroma_conf.get("embedding_version", "1.0"))


def _utc_now() -> str:
    """获取当前 UTC 时间并格式化为标准字符串。"""
    return datetime.now(timezone.utc).strftime(_UTC_FORMAT)


def canonicalize_source_path(source_path: str) -> str:
    """把来源路径规范化为 registry 使用的稳定字符串。

    Windows 下文件路径大小写不敏感，因此使用 casefold() 避免同一文件因大小写差异生成不同记录。
    strict=False 允许文件尚未存在时也能得到稳定绝对路径，便于后续测试和治理。
    """
    normalized = Path(source_path).resolve(strict=False).as_posix()
    return normalized.casefold() if os.name == "nt" else normalized


def build_chunking_version(chunk_size: int, chunk_overlap: int, separators: list[str]) -> str:
    """根据分片参数构造一个稳定的「分片策略版本号」字符串。

    只要 chunk_size / chunk_overlap / separators 其中任意一项变了，
    返回的版本字符串就会不同，从而触发 registry 判定「需要重新分片」。

    :param chunk_size:     每个分片的最大字符数
    :param chunk_overlap:  相邻分片的重叠字符数
    :param separators:     分隔符优先级列表
    :return: 形如 "cs=200;co=20;sep=\\n\\n|。|.|?" 的稳定字符串
    """
    sep_str = "|".join(separators)
    return f"cs={chunk_size};co={chunk_overlap};sep={sep_str}"


class DocumentRegistryStore:
    """RAG 文档注册表：使用 SQLite 记录每个文档的入库状态。

    :param db_path: 可选的自定义数据库路径，None 时使用项目默认路径
    """

    def __init__(self, db_path: str | None = None):
        self.db_path = Path(db_path or DEFAULT_REGISTRY_DB_PATH)
        # parents=True：父目录不存在就创建；exist_ok=True：目录已存在也不报错
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        # 初始化表结构（幂等：反复调用安全）
        self._ensure_schema()

    # ------------------------------------------------------------------
    # 连接 & 建表
    # ------------------------------------------------------------------
    def _connect(self) -> sqlite3.Connection:
        """创建并返回一个配置良好的 SQLite 连接。

        统一配置：
            - timeout=30               : 被锁时最多等待 30 秒
            - row_factory=sqlite3.Row  : 结果行可以用 row["列名"] 访问
            - foreign_keys = ON        : 启用外键约束（以后加子表时有用）
            - journal_mode = WAL       : 读写并发更好
        """
        connection = sqlite3.connect(str(self.db_path), timeout=30)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON;")
        connection.execute("PRAGMA journal_mode = WAL;")
        return connection

    def _ensure_schema(self) -> None:
        """确保 rag_document_registry 表和索引已存在（不存在就创建）。"""
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS rag_document_registry (
                    document_id      TEXT PRIMARY KEY,
                    source_path      TEXT NOT NULL,
                    content_hash     TEXT NOT NULL,
                    parser_version   TEXT NOT NULL,
                    chunking_version TEXT NOT NULL,
                    embedding_model  TEXT NOT NULL,
                    embedding_version TEXT NOT NULL,
                    chunk_count      INTEGER NOT NULL DEFAULT 0,
                    status           TEXT NOT NULL DEFAULT 'active',
                    duplicate_of     TEXT,
                    created_at       TEXT NOT NULL,
                    updated_at       TEXT NOT NULL
                )
                """
            )
            # 兼容旧库：CREATE TABLE IF NOT EXISTS 不会给已有表自动补列。
            columns = {
                row["name"] for row in conn.execute("PRAGMA table_info(rag_document_registry)")
            }
            if "duplicate_of" not in columns:
                conn.execute("ALTER TABLE rag_document_registry ADD COLUMN duplicate_of TEXT")

            # source_path 唯一索引：同一个源文件只允许有一条记录
            conn.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS idx_registry_source_path "
                "ON rag_document_registry(source_path)"
            )
            # status 索引：便于快速筛选 active / failed / archived
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_registry_status "
                "ON rag_document_registry(status)"
            )

    # ------------------------------------------------------------------
    # 基础查询
    # ------------------------------------------------------------------
    def find_by_source_path(self, source_path: str) -> dict[str, Any] | None:
        """按文件绝对路径查找一条 registry 记录。

        :param source_path: 文档来源的绝对路径
        :return: 找到返回字典（含所有字段），没找到返回 None
        """
        canonical_path = canonicalize_source_path(source_path)
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM rag_document_registry WHERE source_path = ?",
                (canonical_path,),
            ).fetchone()
            if row is None and source_path != canonical_path:
                row = conn.execute(
                    "SELECT * FROM rag_document_registry WHERE source_path = ?",
                    (source_path,),
                ).fetchone()
        return dict(row) if row else None

    def find_by_document_id(self, document_id: str) -> dict[str, Any] | None:
        """按稳定 document_id 查找一条 registry 记录。"""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM rag_document_registry WHERE document_id = ?",
                (document_id,),
            ).fetchone()
        return dict(row) if row else None

    def find_active_equivalent_document(
        self,
        *,
        content_hash: str,
        parser_version: str,
        chunking_version: str,
        embedding_model: str,
        embedding_version: str,
        exclude_source_path: str | None = None,
    ) -> dict[str, Any] | None:
        """查找已经 active 的等价文档，用于不同路径相同内容的全局去重。"""
        query = """
            SELECT * FROM rag_document_registry
            WHERE content_hash = ?
              AND parser_version = ?
              AND chunking_version = ?
              AND embedding_model = ?
              AND embedding_version = ?
              AND status = 'active'
        """
        params: list[Any] = [
            content_hash,
            parser_version,
            chunking_version,
            embedding_model,
            embedding_version,
        ]
        if exclude_source_path is not None:
            query += " AND source_path != ?"
            params.append(canonicalize_source_path(exclude_source_path))
        query += " ORDER BY updated_at DESC LIMIT 1"

        with self._connect() as conn:
            row = conn.execute(query, params).fetchone()
        return dict(row) if row else None

    def list_all(self, status: str | None = None) -> list[dict[str, Any]]:
        """列出所有 registry 记录，可按 status 过滤。"""
        query = "SELECT * FROM rag_document_registry"
        params: list[Any] = []
        if status is not None:
            query += " WHERE status = ?"
            params.append(status)
        query += " ORDER BY updated_at DESC"
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # 写入 / 更新
    # ------------------------------------------------------------------
    def upsert_document(
        self,
        *,
        document_id: str,
        source_path: str,
        content_hash: str,
        parser_version: str,
        chunking_version: str,
        embedding_model: str,
        embedding_version: str,
        chunk_count: int,
        status: str = "active",
        duplicate_of: str | None = None,
    ) -> dict[str, Any]:
        """插入或更新一条文档 registry 记录。

        如果 source_path 已经存在一条记录 → 执行 UPDATE（保留原 created_at）；
        否则 → 执行 INSERT（created_at = updated_at = 当前时间）。

        注意：本方法不再额外 SELECT 一次，而是直接根据入参 + 时间戳构造返回字典，
        避免 SQLite WAL 模式下「新连接读刚写入数据」的瞬时竞态。

        :return: 最终写入的完整记录字典
        """
        source_path = canonicalize_source_path(source_path)
        existing = self.find_by_source_path(source_path)
        now = _utc_now()

        with self._connect() as conn:
            if existing:
                # -------------------- UPDATE 分支 --------------------
                created_at = existing["created_at"]  # 创建时间保持不变
                conn.execute(
                    """
                    UPDATE rag_document_registry
                    SET source_path = ?,
                        content_hash = ?,
                        parser_version = ?,
                        chunking_version = ?,
                        embedding_model = ?,
                        embedding_version = ?,
                        chunk_count = ?,
                        status = ?,
                        duplicate_of = ?,
                        updated_at = ?
                    WHERE document_id = ?
                    """,
                    (
                        source_path,
                        content_hash,
                        parser_version,
                        chunking_version,
                        embedding_model,
                        embedding_version,
                        chunk_count,
                        status,
                        duplicate_of,
                        now,
                        existing["document_id"],
                    ),
                )
                # 直接用已知字段构造结果（不用再查一次库）
                return {
                    "document_id": existing["document_id"],
                    "source_path": source_path,
                    "content_hash": content_hash,
                    "parser_version": parser_version,
                    "chunking_version": chunking_version,
                    "embedding_model": embedding_model,
                    "embedding_version": embedding_version,
                    "chunk_count": chunk_count,
                    "status": status,
                    "duplicate_of": duplicate_of,
                    "created_at": created_at,
                    "updated_at": now,
                }
            else:
                # -------------------- INSERT 分支 --------------------
                created_at = now
                updated_at = now
                conn.execute(
                    """
                    INSERT INTO rag_document_registry (
                        document_id, source_path, content_hash,
                        parser_version, chunking_version,
                        embedding_model, embedding_version,
                        chunk_count, status, duplicate_of, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        document_id,
                        source_path,
                        content_hash,
                        parser_version,
                        chunking_version,
                        embedding_model,
                        embedding_version,
                        chunk_count,
                        status,
                        duplicate_of,
                        created_at,
                        updated_at,
                    ),
                )
                return {
                    "document_id": document_id,
                    "source_path": source_path,
                    "content_hash": content_hash,
                    "parser_version": parser_version,
                    "chunking_version": chunking_version,
                    "embedding_model": embedding_model,
                    "embedding_version": embedding_version,
                    "chunk_count": chunk_count,
                    "status": status,
                    "duplicate_of": duplicate_of,
                    "created_at": created_at,
                    "updated_at": updated_at,
                }

    def set_status(self, document_id: str, status: str) -> bool:
        """修改某条记录的状态（active / duplicate / failed / archived）。"""
        now = _utc_now()
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE rag_document_registry SET status = ?, updated_at = ? WHERE document_id = ?",
                (status, now, document_id),
            )
            return cur.rowcount > 0

    def delete_document(self, document_id: str) -> bool:
        """按 document_id 删除一条 registry 记录（注意：Chroma 的 chunk 需要调用方单独删）。"""
        with self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM rag_document_registry WHERE document_id = ?",
                (document_id,),
            )
            return cur.rowcount > 0
