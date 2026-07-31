"""基于 Redis 的 LangGraph Checkpointer 实现。

实现 BaseCheckpointSaver 接口，把 LangGraph 的 checkpoint 状态持久化到 Redis，
解决 ``MemorySaver``（进程内）重启丢失会话状态的核心问题。

Redis 不可用时自动降级到 ``MemorySaver``，主链路不阻断。
序列化方式：``pickle``（用户已选择，不需要 msgspec 依赖）。

Redis Key 空间（全部带 TTL，由 config/memory.yml 的 checkpoint.ttl_seconds 控制，默认 7 天）：

* ``ckpt:storage:{thread_id}:{checkpoint_ns}`` Hash
    * field: ``checkpoint_id`` → value: ``pickle((ckpt_bytes, meta_bytes, parent_cp_id))``
* ``ckpt:writes:{thread_id}:{checkpoint_ns}:{checkpoint_id}`` Hash
    * field: ``task_id|WRITES_IDX_MAP_idx`` → value: ``pickle((task_id, ch, val_bytes, task_path))``
* ``ckpt:blobs:{thread_id}:{checkpoint_ns}:{channel}:{version}`` String
    * value: ``pickle((type_tag, bytes))``
"""

from __future__ import annotations

import logging
import pickle
import random
from collections.abc import AsyncIterator, Iterator, Sequence
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
    WRITES_IDX_MAP,
    BaseCheckpointSaver,
    ChannelVersions,
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
    get_checkpoint_id,
    get_checkpoint_metadata,
)
from langgraph.checkpoint.memory import InMemorySaver

from memory.redis_client import get_redis_sync
from utils.config_handler import load_memory_config

logger = logging.getLogger(__name__)

_memory_conf = load_memory_config()
_checkpoint_conf: dict = _memory_conf.get("checkpoint", {}) or {}
DEFAULT_TTL_SECONDS = int(_checkpoint_conf.get("ttl_seconds", 604800))  # 默认 7 天

KEY_PREFIX_STORAGE = "ckpt:storage"       # Hash:  thread_id:ns -> {cp_id -> tuple}
KEY_PREFIX_WRITES = "ckpt:writes"         # Hash:  thread_id:ns:cp_id -> {task_id|idx -> write}
KEY_PREFIX_BLOBS = "ckpt:blobs"           # String: thread_id:ns:ch:ver -> blob


class RedisCheckpointer(BaseCheckpointSaver):
    """Redis 持久化 LangGraph Checkpointer，Redis 不可用时自动降级。"""

    def __init__(self, *, serde=None, ttl_seconds: int | None = None) -> None:
        super().__init__(serde=serde)
        self._ttl = int(ttl_seconds or DEFAULT_TTL_SECONDS)
        # Redis 不可用时的降级兜底（进程内）
        self._fallback = InMemorySaver(serde=serde)

    # ------------------------------------------------------------------
    # 内部工具：检测/获取 Redis 客户端
    # ------------------------------------------------------------------
    def _get_redis(self):
        """获取同步 Redis 客户端；返回 None 表示应走降级。"""
        return get_redis_sync()

    def _degraded(self, r) -> bool:
        return r is None

    # ------------------------------------------------------------------
    # 序列化辅助（统一用 pickle 字节；与 InMemorySaver 类似的 loads_typed/dumps_typed 协议）
    # ------------------------------------------------------------------
    @staticmethod
    def _dumps_bytes(data: Any) -> bytes:
        return pickle.dumps(data)

    @staticmethod
    def _loads_bytes(b: bytes | str | None) -> Any:
        if b is None:
            return None
        if isinstance(b, str):
            b = b.encode("latin-1") if not b.startswith("{") else b.encode("utf-8")
        try:
            return pickle.loads(b)
        except Exception:
            # 兼容 redis decode_responses=True 但值被存为字符串的异常场景
            try:
                import base64
                return pickle.loads(base64.b64decode(b))
            except Exception:
                logger.exception("Redis checkpoint 反序列化失败，丢弃该条记录")
                return None

    # ------------------------------------------------------------------
    # blobs 读写
    # ------------------------------------------------------------------
    def _save_blobs(self, thread_id: str, checkpoint_ns: str,
                    versions: ChannelVersions, values: dict[str, Any]) -> None:
        r = self._get_redis()
        if self._degraded(r):
            return
        for k, v in versions.items():
            key = f"{KEY_PREFIX_BLOBS}:{thread_id}:{checkpoint_ns}:{k}:{v}"
            if k in values:
                typed_bytes = self.serde.dumps_typed(values[k])
            else:
                # 空值标记：用 serde.dumps_typed(None) 得到 ("empty", b"") 形式
                typed_bytes = self.serde.dumps_typed(None)
            r.set(key, self._dumps_bytes(typed_bytes), ex=self._ttl)

    def _load_blobs(self, thread_id: str, checkpoint_ns: str,
                    versions: ChannelVersions) -> dict[str, Any]:
        r = self._get_redis()
        if self._degraded(r):
            return {}
        result: dict[str, Any] = {}
        for k, ver in versions.items():
            key = f"{KEY_PREFIX_BLOBS}:{thread_id}:{checkpoint_ns}:{k}:{ver}"
            raw = r.get(key)
            if raw is None:
                continue
            typed = self._loads_bytes(raw)
            if typed is None:
                continue
            # InMemorySaver 里用 loads_typed 还原
            try:
                val = self.serde.loads_typed(typed)
            except Exception:
                logger.exception("Blob loads_typed 失败 key=%s", key)
                continue
            if val is None:
                # empty 标记（tag=empty）
                continue
            result[k] = val
        return result

    # ------------------------------------------------------------------
    # get_tuple / get
    # ------------------------------------------------------------------
    def get_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        r = self._get_redis()
        if self._degraded(r):
            return self._fallback.get_tuple(config)

        thread_id: str = config["configurable"]["thread_id"]
        checkpoint_ns: str = config["configurable"].get("checkpoint_ns", "")
        requested_cp_id = get_checkpoint_id(config)

        storage_key = f"{KEY_PREFIX_STORAGE}:{thread_id}:{checkpoint_ns}"

        # 确定要读取的 checkpoint_id
        checkpoint_id = requested_cp_id
        if not checkpoint_id:
            # 取最新：用 HKEYS 按字典序最大值（LangGraph checkpoint id 是可排序的字符串）
            all_ids = r.hkeys(storage_key)
            if not all_ids:
                return None
            checkpoint_id = max(all_ids)

        raw_entry = r.hget(storage_key, checkpoint_id)
        if raw_entry is None:
            return None
        entry = self._loads_bytes(raw_entry)
        if entry is None or not isinstance(entry, tuple) or len(entry) < 3:
            logger.warning("checkpoint entry 格式损坏 thread=%s cp=%s", thread_id, checkpoint_id)
            return None
        checkpoint_b, metadata_b, parent_cp_id = entry

        # 读取 pending writes
        writes_key = f"{KEY_PREFIX_WRITES}:{thread_id}:{checkpoint_ns}:{checkpoint_id}"
        writes_map = r.hgetall(writes_key) or {}
        pending_writes = []
        for _field, raw_write in writes_map.items():
            write = self._loads_bytes(raw_write)
            if write is None or not isinstance(write, tuple) or len(write) < 4:
                continue
            tid, ch, val_b, tpath = write
            try:
                val = self.serde.loads_typed(val_b)
            except Exception:
                continue
            pending_writes.append((tid, ch, val))

        checkpoint_: Checkpoint
        try:
            checkpoint_ = self.serde.loads_typed(checkpoint_b)
        except Exception:
            logger.exception("checkpoint loads_typed 失败 thread=%s cp=%s", thread_id, checkpoint_id)
            return None
        metadata: CheckpointMetadata
        try:
            metadata = self.serde.loads_typed(metadata_b)
        except Exception:
            logger.exception("checkpoint metadata loads_typed 失败 thread=%s cp=%s", thread_id, checkpoint_id)
            return None

        loaded_blobs = self._load_blobs(thread_id, checkpoint_ns, checkpoint_.get("channel_versions", {}))

        parent_config = (
            {
                "configurable": {
                    "thread_id": thread_id,
                    "checkpoint_ns": checkpoint_ns,
                    "checkpoint_id": parent_cp_id,
                }
            }
            if parent_cp_id else None
        )

        effective_config = {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_ns": checkpoint_ns,
                "checkpoint_id": checkpoint_id,
            }
        }

        return CheckpointTuple(
            config=effective_config,
            checkpoint={
                **checkpoint_,
                "channel_values": loaded_blobs,
            },
            metadata=metadata,
            pending_writes=pending_writes,
            parent_config=parent_config,
        )

    # ------------------------------------------------------------------
    # list
    # ------------------------------------------------------------------
    def list(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> Iterator[CheckpointTuple]:
        r = self._get_redis()
        if self._degraded(r):
            for item in self._fallback.list(config, filter=filter, before=before, limit=limit):
                yield item
            return

        thread_ids = (config["configurable"]["thread_id"],) if config else None
        cfg_ns = config["configurable"].get("checkpoint_ns") if config else None
        cfg_cp_id = get_checkpoint_id(config) if config else None
        before_cp_id = get_checkpoint_id(before) if before else None

        # 为了不做 SCAN 遍历整个 Redis（线上风险），当 thread_id 未指定时降级返回空
        # 这与 InMemorySaver 行为略有不同，但安全可控；如需全量可由运维指定 thread_id 列表
        if thread_ids is None:
            return

        for thread_id in thread_ids:
            # 枚举所有 ns：此处没有独立的 ns 索引，所以只查 ""（默认）和已有记录
            # 使用一个简单启发：如果 cfg_ns 已指定就只查它；否则先查默认空 ns
            ns_list = (cfg_ns,) if cfg_ns is not None else ("",)
            for checkpoint_ns in ns_list:
                storage_key = f"{KEY_PREFIX_STORAGE}:{thread_id}:{checkpoint_ns}"
                all_entries = r.hgetall(storage_key) or {}
                for checkpoint_id in sorted(all_entries.keys(), reverse=True):
                    if cfg_cp_id and checkpoint_id != cfg_cp_id:
                        continue
                    if before_cp_id and checkpoint_id >= before_cp_id:
                        continue
                    entry = self._loads_bytes(all_entries[checkpoint_id])
                    if entry is None or not isinstance(entry, tuple) or len(entry) < 3:
                        continue
                    checkpoint_b, metadata_b, parent_cp_id = entry
                    try:
                        checkpoint_: Checkpoint = self.serde.loads_typed(checkpoint_b)
                        metadata: CheckpointMetadata = self.serde.loads_typed(metadata_b)
                    except Exception:
                        continue
                    if filter and not all(metadata.get(k) == v for k, v in filter.items()):
                        continue
                    if limit is not None and limit <= 0:
                        return
                    if limit is not None:
                        limit -= 1

                    loaded_blobs = self._load_blobs(
                        thread_id, checkpoint_ns, checkpoint_.get("channel_versions", {})
                    )

                    writes_key = f"{KEY_PREFIX_WRITES}:{thread_id}:{checkpoint_ns}:{checkpoint_id}"
                    writes_map = r.hgetall(writes_key) or {}
                    pending_writes = []
                    for raw_write in writes_map.values():
                        w = self._loads_bytes(raw_write)
                        if w is None or not isinstance(w, tuple) or len(w) < 4:
                            continue
                        tid, ch, val_b, _tpath = w
                        try:
                            val = self.serde.loads_typed(val_b)
                        except Exception:
                            continue
                        pending_writes.append((tid, ch, val))

                    parent_config = (
                        {
                            "configurable": {
                                "thread_id": thread_id,
                                "checkpoint_ns": checkpoint_ns,
                                "checkpoint_id": parent_cp_id,
                            }
                        }
                        if parent_cp_id else None
                    )
                    yield CheckpointTuple(
                        config={
                            "configurable": {
                                "thread_id": thread_id,
                                "checkpoint_ns": checkpoint_ns,
                                "checkpoint_id": checkpoint_id,
                            }
                        },
                        checkpoint={
                            **checkpoint_,
                            "channel_values": loaded_blobs,
                        },
                        metadata=metadata,
                        pending_writes=pending_writes,
                        parent_config=parent_config,
                    )

    # ------------------------------------------------------------------
    # put
    # ------------------------------------------------------------------
    def put(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        r = self._get_redis()
        if self._degraded(r):
            return self._fallback.put(config, checkpoint, metadata, new_versions)

        c = checkpoint.copy()
        thread_id = config["configurable"]["thread_id"]
        checkpoint_ns = config["configurable"].get("checkpoint_ns", "")
        values: dict[str, Any] = c.pop("channel_values")  # type: ignore[misc]

        # 1) 写入 blobs
        self._save_blobs(thread_id, checkpoint_ns, new_versions, values)

        # 2) 写入 checkpoint 主体 + metadata + parent
        storage_key = f"{KEY_PREFIX_STORAGE}:{thread_id}:{checkpoint_ns}"
        parent_cp_id = config["configurable"].get("checkpoint_id")
        cp_bytes = self.serde.dumps_typed(c)
        meta_bytes = self.serde.dumps_typed(get_checkpoint_metadata(config, metadata))
        entry = (cp_bytes, meta_bytes, parent_cp_id)
        r.hset(storage_key, checkpoint["id"], self._dumps_bytes(entry))
        r.expire(storage_key, self._ttl)

        return {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_ns": checkpoint_ns,
                "checkpoint_id": checkpoint["id"],
            }
        }

    # ------------------------------------------------------------------
    # put_writes
    # ------------------------------------------------------------------
    def put_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        r = self._get_redis()
        if self._degraded(r):
            return self._fallback.put_writes(config, writes, task_id, task_path)

        thread_id = config["configurable"]["thread_id"]
        checkpoint_ns = config["configurable"].get("checkpoint_ns", "")
        checkpoint_id = config["configurable"]["checkpoint_id"]
        writes_key = f"{KEY_PREFIX_WRITES}:{thread_id}:{checkpoint_ns}:{checkpoint_id}"

        # 和 InMemorySaver 保持一致：读取现有 writes 用于去重（WRITES_IDX_MAP 分支）
        existing_fields: set[str] = set()
        if r.exists(writes_key):
            existing_fields = set(r.hkeys(writes_key) or [])

        for idx, (ch, v) in enumerate(writes):
            inner_idx = WRITES_IDX_MAP.get(ch, idx)
            field = f"{task_id}|{inner_idx}"
            if inner_idx >= 0 and field in existing_fields:
                continue
            val_bytes = self.serde.dumps_typed(v)
            payload = (task_id, ch, val_bytes, task_path)
            r.hset(writes_key, field, self._dumps_bytes(payload))

        r.expire(writes_key, self._ttl)

    # ------------------------------------------------------------------
    # delete_thread
    # ------------------------------------------------------------------
    def delete_thread(self, thread_id: str) -> None:
        r = self._get_redis()
        if self._degraded(r):
            return self._fallback.delete_thread(thread_id)

        # 删除 storage / writes 相关 Key（启发式：SCAN 前缀匹配）
        prefixes = [
            f"{KEY_PREFIX_STORAGE}:{thread_id}:",
            f"{KEY_PREFIX_WRITES}:{thread_id}:",
            f"{KEY_PREFIX_BLOBS}:{thread_id}:",
        ]
        try:
            for prefix in prefixes:
                cursor = 0
                while True:
                    cursor, keys = r.scan(cursor=cursor, match=f"{prefix}*", count=200)
                    if keys:
                        r.delete(*keys)
                    if cursor == 0:
                        break
        except Exception:
            logger.exception("delete_thread SCAN 清理异常 thread=%s", thread_id)

    # ------------------------------------------------------------------
    # Async 版本（同步跑 in thread；和 InMemorySaver 一致）
    # ------------------------------------------------------------------
    async def aget_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        return self.get_tuple(config)

    async def alist(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> AsyncIterator[CheckpointTuple]:
        for item in self.list(config, filter=filter, before=before, limit=limit):
            yield item

    async def aput(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        return self.put(config, checkpoint, metadata, new_versions)

    async def aput_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        return self.put_writes(config, writes, task_id, task_path)

    async def adelete_thread(self, thread_id: str) -> None:
        return self.delete_thread(thread_id)

    # ------------------------------------------------------------------
    # 版本号生成（与 InMemorySaver 完全一致，保证序列化格式兼容）
    # ------------------------------------------------------------------
    def get_next_version(self, current: str | None, channel: None) -> str:
        if current is None:
            current_v = 0
        elif isinstance(current, int):
            current_v = current
        else:
            current_v = int(current.split(".")[0])
        next_v = current_v + 1
        next_h = random.random()
        return f"{next_v:032}.{next_h:016}"
