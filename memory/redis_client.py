"""Redis 连接池客户端模块。

提供带自动降级能力的 Redis 同步/异步连接池。
Redis 不可用时自动标记为 DEGRADED，上层调用方（如 RedisCheckpointer）
检测到降级后自动回退到内存版 MemorySaver，确保主链路不中断。
"""

from __future__ import annotations

import logging
import os
from typing import Optional

from utils.config_handler import load_memory_config

logger = logging.getLogger(__name__)

_memory_conf = load_memory_config()
_redis_conf: dict = _memory_conf.get("redis", {}) or {}

DEFAULT_REDIS_URL = _redis_conf.get("url") or os.getenv("REDIS_URL", "redis://localhost:6379/0")
DEFAULT_MAX_CONN = int(_redis_conf.get("max_connections", 20))
DEFAULT_SOCKET_TIMEOUT = int(_redis_conf.get("socket_timeout", 3))
DEFAULT_SOCKET_CONNECT_TIMEOUT = int(_redis_conf.get("socket_connect_timeout", 3))

# 三态：None=未初始化，"DEGRADED"=已降级，redis.Redis=正常实例
_sync_redis: object = None
_sync_pool: object = None


def get_redis_sync():
    """获取同步 Redis 客户端实例（带连接池 + 自动降级）。

    首次调用时建立连接池；若 Redis 不可用（ping 失败 / 连接超时），
    标记为 DEGRADED 并返回 None。后续调用直接返回 None 不会反复尝试。
    调用方应检测返回值是否为 None，为 None 时走降级逻辑。
    """
    global _sync_redis, _sync_pool
    if _sync_redis == "DEGRADED":
        return None
    if _sync_redis is not None:
        return _sync_redis

    try:
        import redis as _redis_mod
    except ImportError:
        logger.warning("缺少 redis 依赖，Checkpointer 自动降级到 MemorySaver")
        _sync_redis = "DEGRADED"
        return None

    try:
        _sync_pool = _redis_mod.ConnectionPool.from_url(
            DEFAULT_REDIS_URL,
            max_connections=DEFAULT_MAX_CONN,
            socket_timeout=DEFAULT_SOCKET_TIMEOUT,
            socket_connect_timeout=DEFAULT_SOCKET_CONNECT_TIMEOUT,
            decode_responses=False,
        )
        client = _redis_mod.Redis(connection_pool=_sync_pool)
        client.ping()
        logger.info("[Redis] 同步连接池初始化成功 url=%s", DEFAULT_REDIS_URL)
        _sync_redis = client
        return client
    except Exception as exc:
        logger.warning("[Redis] 同步连接失败，自动降级：%s", exc)
        _sync_redis = "DEGRADED"
        return None


def is_redis_available_sync() -> bool:
    """判断同步 Redis 是否可用（非降级状态）。"""
    return get_redis_sync() is not None


def reset_redis_state() -> None:
    """重置 Redis 连接状态（仅用于测试 / 手动触发重连）。"""
    global _sync_redis, _sync_pool
    _sync_redis = None
    _sync_pool = None
    logger.info("[Redis] 连接状态已重置，下次调用将重新尝试连接")
