"""Supervisor runner — serial multi-agent Header + experts."""

from __future__ import annotations

import uuid
from collections.abc import Iterator
from typing import Any

from agent.supervisor.graph import (
    build_initial_state,
    build_supervisor_graph,
    make_run_config,
    stream_supervisor_events,
)
from memory.checkpoint_redis import RedisCheckpointer
from memory.redis_client import is_redis_available_sync
from utils.logger_handler import logger


class SupervisorRunner:
    """Serial multi-agent supervisor with Header planning and expert dispatch."""

    def __init__(self, *, db: Any = None, memory_service: Any = None):
        self.checkpointer = RedisCheckpointer()
        self._db = db
        self._memory_service = memory_service
        self._graph = build_supervisor_graph(
            checkpointer=self.checkpointer,
            db=db,
            memory_service=memory_service,
        )
        logger.info(
            "[Supervisor初始化] Checkpointer=RedisCheckpointer｜Redis可用=%s",
            is_redis_available_sync(),
        )

    def execute_stream_events(
        self,
        query: str,
        thread_id: str,
        memory_context: str = "",
        *,
        db: Any = None,
        memory_service: Any = None,
        user_id: str = "",
        session_id: str = "",
        **_: Any,
    ) -> Iterator[dict[str, Any]]:
        """Stream supervisor graph execution as product SSE-oriented events."""
        effective_db = db if db is not None else self._db
        effective_memory_service = memory_service if memory_service is not None else self._memory_service

        if effective_db is not self._db or effective_memory_service is not self._memory_service:
            graph = build_supervisor_graph(
                checkpointer=self.checkpointer,
                db=effective_db,
                memory_service=effective_memory_service,
            )
        else:
            graph = self._graph

        trace_id = uuid.uuid4().hex[:12]
        config = make_run_config(thread_id)
        config["configurable"]["trace_id"] = trace_id

        initial_state = build_initial_state(
            query=query,
            thread_id=thread_id,
            memory_context=memory_context,
            user_id=user_id,
            session_id=session_id,
        )

        logger.info("[Supervisor请求] 链路ID=%s｜会话ID=%s｜开始处理", trace_id, thread_id)

        try:
            yield from stream_supervisor_events(
                graph,
                initial_state=initial_state,
                config=config,
            )
        finally:
            logger.info("[Supervisor请求] 链路ID=%s｜会话ID=%s｜处理结束", trace_id, thread_id)

    def execute_stream(
        self,
        query: str,
        thread_id: str,
        memory_context: str = "",
        **kwargs: Any,
    ) -> Iterator[str]:
        """Stream final answer tokens only."""
        for evt in self.execute_stream_events(
            query,
            thread_id,
            memory_context,
            **kwargs,
        ):
            if evt.get("event") == "token":
                data = evt.get("data") or {}
                content = str(data.get("content") or "")
                if content:
                    yield content


# Backward-compatible alias removed — use SupervisorRunner / get_agent()


def get_agent(**kwargs: Any) -> SupervisorRunner:
    """Factory for a SupervisorRunner instance."""
    return SupervisorRunner(**kwargs)


if __name__ == "__main__":
    runner = SupervisorRunner()
    for chunk in runner.execute_stream("北京天气如何", thread_id="local-user:demo-session"):
        print(chunk, end="", flush=True)
