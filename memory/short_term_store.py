"""L1 短期记忆：基于 Redis List 的会话滚动窗口。

每个 session 对应：
- LIST  key  = short_term:{session_id}:turns      —— 存储轮次 JSON
- STRING key = short_term:{session_id}:counter    —— turn_index 自增计数器
- STRING key = short_term:{session_id}:last_turn_ids —— JSON 数组，记录窗口内每轮
  覆盖的 chat_message_id，摘要生成时用于去重

当 LIST 长度达到 l1_turns_window（默认 20，10 轮 = 20 条消息）时，
由 orchestrator 触发 L2 摘要生成，摘要成功后通过 trim_tail 把被覆盖的旧轮次裁掉。
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Iterable

from memory.redis_client import get_redis_sync, is_redis_available_sync
from memory.types import SessionTurn
from utils.config_handler import memory_conf

_logger = logging.getLogger(__name__)


class ShortTermStore:
    """L1 短期记忆会话窗口存储。

    采用 "按轮（turn）" 为单位存储（user + assistant 一对 = 1 轮），
    与 memory_conf.l1_messages_window 保持概念一致（但使用 turns 更容易计数）。
    """

    # key prefixes
    PREFIX_TURNS = "short_term:{session_id}:turns"
    PREFIX_COUNTER = "short_term:{session_id}:counter"
    PREFIX_MSGIDS = "short_term:{session_id}:last_turn_ids"

    def __init__(self) -> None:
        short_term_conf = (memory_conf or {}).get("short_term_ttl", {}) if memory_conf else {}
        # 兼容旧版 memory.yml：优先读 messages_window 再读 turns_window
        self._ttl_seconds = int(
            (short_term_conf.get("ttl_days", 7) if isinstance(short_term_conf, dict) else 7)
            * 24 * 3600
        )
        self._max_messages = int(
            (memory_conf or {}).get("l1_messages_window", 20) if memory_conf else 20
        )
        # 每轮 2 条消息（user+assistant），换算成 turns
        self._max_turns = max(2, self._max_messages // 2)

    # ---- key helpers -----------------------------------------------------
    @staticmethod
    def _k_turns(session_id: str) -> str:
        return ShortTermStore.PREFIX_TURNS.format(session_id=session_id)

    @staticmethod
    def _k_counter(session_id: str) -> str:
        return ShortTermStore.PREFIX_COUNTER.format(session_id=session_id)

    @staticmethod
    def _k_msgids(session_id: str) -> str:
        return ShortTermStore.PREFIX_MSGIDS.format(session_id=session_id)

    # ---- public API ------------------------------------------------------
    @property
    def max_turns(self) -> int:
        return self._max_turns

    @property
    def ttl_seconds(self) -> int:
        return self._ttl_seconds

    def append_turn(
        self,
        session_id: str,
        user_message: str,
        assistant_message: str,
        tool_calls: object | None = None,
        user_msg_id: str | None = None,
        assistant_msg_id: str | None = None,
    ) -> SessionTurn:
        """追加一轮对话到窗口尾部。成功返回该轮 SessionTurn。

        如果 Redis 不可用，降级为 no-op（不写 Redis），但仍然返回
        一个新的 SessionTurn（保证上层 API 契约不被破坏）。
        """
        tool_calls_json: str | None = None
        if tool_calls is not None:
            try:
                tool_calls_json = json.dumps(tool_calls, ensure_ascii=False)
            except Exception:
                tool_calls_json = None

        # ---- redis 不可用时：降级 ----
        if not is_redis_available_sync():
            _logger.warning("[ShortTerm] Redis 不可用，append_turn 降级为 no-op (session=%s)", session_id)
            return SessionTurn(
                turn_index=0,
                user_message=user_message,
                assistant_message=assistant_message,
                tool_calls=tool_calls_json,
                created_at=datetime.now(timezone.utc).isoformat(),
            )

        r = get_redis_sync()
        pipe = r.pipeline()

        counter_key = self._k_counter(session_id)
        turns_key = self._k_turns(session_id)
        msgids_key = self._k_msgids(session_id)

        turn_index = int(r.incr(counter_key))
        created_at = datetime.now(timezone.utc).isoformat()
        turn = SessionTurn(
            turn_index=turn_index,
            user_message=user_message,
            assistant_message=assistant_message,
            tool_calls=tool_calls_json,
            created_at=created_at,
        )

        # 存 turn（JSON）
        pipe.rpush(turns_key, json.dumps(turn.__dict__, ensure_ascii=False))

        # 存消息 ID（用于去重）
        old_raw = r.get(msgids_key)
        try:
            old_ids: list[str] = json.loads(old_raw) if old_raw else []
        except Exception:
            old_ids = []
        if user_msg_id:
            old_ids.append(user_msg_id)
        if assistant_msg_id:
            old_ids.append(assistant_msg_id)
        # 只保留最近 _max_messages 个 id，避免无限增长
        if len(old_ids) > self._max_messages:
            old_ids = old_ids[-self._max_messages:]
        pipe.set(msgids_key, json.dumps(old_ids, ensure_ascii=False))

        # 刷新 TTL
        pipe.expire(turns_key, self._ttl_seconds)
        pipe.expire(counter_key, self._ttl_seconds)
        pipe.expire(msgids_key, self._ttl_seconds)

        pipe.execute()
        return turn

    def get_turns(self, session_id: str, limit: int | None = None) -> list[SessionTurn]:
        """读取所有（或最近 N 条）轮次。"""
        if not is_redis_available_sync():
            _logger.warning("[ShortTerm] Redis 不可用，get_turns 返回空 (session=%s)", session_id)
            return []
        r = get_redis_sync()
        limit = limit if limit and limit > 0 else self._max_turns
        # 取尾部 limit 个（最新轮次）
        raw_list = r.lrange(self._k_turns(session_id), -limit, -1) or []
        return self._decode_turns(raw_list)

    def get_turn_count(self, session_id: str) -> int:
        if not is_redis_available_sync():
            return 0
        return int(get_redis_sync().llen(self._k_turns(session_id)) or 0)

    def is_window_full(self, session_id: str) -> bool:
        """窗口是否已达到需要生成摘要的阈值。"""
        return self.get_turn_count(session_id) >= self._max_turns

    def get_covered_msg_ids(self, session_id: str) -> list[str]:
        if not is_redis_available_sync():
            return []
        raw = get_redis_sync().get(self._k_msgids(session_id))
        try:
            return list(json.loads(raw)) if raw else []
        except Exception:
            return []

    def trim_tail(self, session_id: str, turns_to_remove: int) -> int:
        """从 LIST 头部裁掉旧轮次（摘要完成后由 orchestrator 调用）。

        返回实际删除的轮次数量。
        """
        if not is_redis_available_sync():
            return 0
        if turns_to_remove <= 0:
            return 0
        r = get_redis_sync()
        key = self._k_turns(session_id)
        current_len = int(r.llen(key) or 0)
        # LIST 是从左 (头) 到右 (尾)：index 0 最早
        # trim 后仅保留 [turns_to_remove, -1]
        keep_start = turns_to_remove
        if keep_start >= current_len:
            # 全部删掉
            r.delete(key)
            actual = current_len
        else:
            r.ltrim(key, keep_start, -1)
            actual = turns_to_remove
        # 刷新 TTL
        r.expire(key, self._ttl_seconds)
        # msg_ids 同步裁剪（删掉头尾 turns_to_remove * 2 个 id）
        msgids_key = self._k_msgids(session_id)
        old_raw = r.get(msgids_key)
        if old_raw:
            try:
                old_ids: list[str] = json.loads(old_raw)
                to_drop = turns_to_remove * 2
                if to_drop >= len(old_ids):
                    r.delete(msgids_key)
                else:
                    remaining = old_ids[to_drop:]
                    r.set(msgids_key, json.dumps(remaining, ensure_ascii=False))
                    r.expire(msgids_key, self._ttl_seconds)
            except Exception:
                pass
        return actual

    def clear_session(self, session_id: str) -> None:
        if not is_redis_available_sync():
            return
        r = get_redis_sync()
        r.delete(self._k_turns(session_id), self._k_counter(session_id), self._k_msgids(session_id))

    # ---- internal helpers ------------------------------------------------
    @staticmethod
    def _decode_turns(raw_list: Iterable[bytes | str]) -> list[SessionTurn]:
        out: list[SessionTurn] = []
        for raw in raw_list:
            try:
                obj = json.loads(raw.decode("utf-8") if isinstance(raw, bytes) else raw)
                out.append(
                    SessionTurn(
                        turn_index=int(obj.get("turn_index", 0)),
                        user_message=str(obj.get("user_message", "")),
                        assistant_message=str(obj.get("assistant_message", "")),
                        tool_calls=obj.get("tool_calls"),
                        created_at=obj.get("created_at"),
                    )
                )
            except Exception as e:
                _logger.warning("[ShortTerm] 跳过损坏的 turn 记录: %s", e)
                continue
        return out
