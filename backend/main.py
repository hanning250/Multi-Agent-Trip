"""后端 API 主入口文件。"""
from __future__ import annotations

import json
import sys
from collections.abc import Iterator
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from utils.config_validator import validate_all_configs
from utils.logger_handler import logger

_startup_validation = validate_all_configs()
logger.info(
    "[启动校验] 执行配置校验：%d 错误 / %d 警告",
    _startup_validation.error_count,
    _startup_validation.warning_count,
)
if not _startup_validation.ok:
    logger.error(
        "[启动校验] 存在 error 级配置问题，打印完整报告后退出：\n%s",
        _startup_validation.report(),
    )
    print(_startup_validation.report(), file=sys.stderr)
    sys.exit(1)
if _startup_validation.warning_count > 0:
    logger.warning(
        "[启动校验] 存在 warning 级配置问题（不阻断启动，部分工具可能不可用）：\n%s",
        _startup_validation.report(),
    )
else:
    logger.info("[启动校验] 配置校验全部通过 ✅")

_SERVICE_STARTED_AT = datetime.now(timezone.utc).isoformat()

from agent.runner import SupervisorRunner  # noqa: E402
from agent.tools.runtime.tool_health import check_all_tool_health  # noqa: E402
from conversation.service import ConversationService  # noqa: E402
from memory.identity import resolve_conversation_identity  # noqa: E402
from memory.service import MemoryService  # noqa: E402
from memory.types import MemoryRecord  # noqa: E402
from memory.orchestrator import MemoryOrchestrator, get_memory_orchestrator  # noqa: E402

from db.base import init_db, validate_db_connection
init_db()
validate_db_connection()
logger.info("[数据库] MySQL 连接已初始化")


class ChatRequest(BaseModel):
    """聊天请求的数据格式定义。"""
    message: str = Field(..., min_length=1, description="用户输入的聊天内容")
    session_id: str | None = Field(default=None, description="会话标识，用于恢复当前会话的短期记忆")
    user_id: str | None = Field(default=None, description="用户标识，当前默认本地单用户，预留多用户隔离")


class HealthResponse(BaseModel):
    """健康检查接口的返回数据格式。"""
    status: Literal["ok", "degraded"]
    config: dict[str, object]
    tools: list[dict[str, object]]
    started_at: str


class ToolHealthResponse(BaseModel):
    """工具健康检查接口的返回格式。"""
    ok: bool
    items: list[dict[str, object]]


@lru_cache(maxsize=1)
def get_agent() -> SupervisorRunner:
    """单例模式创建并返回 SupervisorRunner 实例。"""
    return SupervisorRunner(memory_service=get_memory_service())


@lru_cache(maxsize=1)
def get_memory_service() -> MemoryService:
    """单例模式创建并返回记忆服务实例。"""
    return MemoryService()


@lru_cache(maxsize=1)
def get_conversation_service() -> ConversationService:
    """单例模式创建并返回会话服务实例。"""
    return ConversationService()


@lru_cache(maxsize=1)
def _orch() -> MemoryOrchestrator:
    return get_memory_orchestrator()


def sse_event(event: str, data: dict[str, object]) -> str:
    """把事件名和数据包装成 SSE 协议格式。"""
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"



_TOOL_EXPLAIN_LABELS = {
    "get_weather": ("天气工具", "查询目的地天气"),
    "get_train_traffic": ("交通工具", "查询火车/高铁车次"),
    "get_current_date": ("日期工具", "确认当前日期"),
    "get_tool_health": ("工具健康检查", "确认工具链可用性"),
}

_MEMORY_TYPE_LABELS = {
    "profile": "用户画像",
    "preference": "偏好",
    "dislike": "避雷偏好",
    "constraint": "约束条件",
    "episodic": "旅行经历",
    "trip_history": "旅行经历",
}


def explain_tool_label(tool_name: str) -> str:
    return _TOOL_EXPLAIN_LABELS.get(tool_name, (tool_name, "调用辅助能力"))[0]


def explain_tool_action(tool_name: str) -> str:
    return _TOOL_EXPLAIN_LABELS.get(tool_name, (tool_name, "调用辅助能力"))[1]


def memory_to_explain_item(record: MemoryRecord) -> dict[str, object]:
    return {
        "id": record.id,
        "type": record.type,
        "type_label": _MEMORY_TYPE_LABELS.get(record.type, record.type),
        "content": record.content,
        "confidence": record.confidence,
    }


def build_capabilities(tool_names: set[str], memory_records: list[MemoryRecord]) -> list[dict[str, str]]:
    capabilities = [
        {
            "id": tool_name,
            "label": explain_tool_label(tool_name),
            "detail": explain_tool_action(tool_name),
        }
        for tool_name in sorted(tool_names)
    ]
    if memory_records:
        capabilities.append(
            {
                "id": "memory",
                "label": "记忆系统",
                "detail": "使用了与本次问题相关的历史偏好",
            }
        )
    return capabilities


def build_evidence(tool_summaries: dict[str, str], memory_records: list[MemoryRecord]) -> list[dict[str, str]]:
    evidence = [
        {
            "id": f"tool-{tool_name}",
            "label": explain_tool_label(tool_name),
            "content": summary or f"已完成{explain_tool_action(tool_name)}",
        }
        for tool_name, summary in tool_summaries.items()
    ]
    evidence.extend(
        {
            "id": f"memory-{record.id}",
            "label": _MEMORY_TYPE_LABELS.get(record.type, record.type),
            "content": record.content,
        }
        for record in memory_records
    )
    return evidence


def _question_already_streamed(chunks: list[str], question: str) -> bool:
    if not question:
        return True
    combined = "".join(chunks)
    return question in combined or f"{question}\n" in combined


def stream_agent_response(request: ChatRequest) -> Iterator[str]:
    identity = resolve_conversation_identity(
        session_id=request.session_id,
        user_id=request.user_id,
    )
    memory_service = get_memory_service()

    # -------------------- 三层记忆聚合（L1 + L2 + L3）--------------------
    from db.base import session_scope  # noqa: E402
    try:
        with session_scope() as db:
            working_memory = _orch().build_working_memory(
                db,
                session_id=identity.session_id,
                user_id=identity.user_id,
                current_query=request.message,
                include_l3=True,
            )
    except Exception as exc:
        logger.warning("[chat_stream] 三层聚合失败，降级仅 L3：%s", exc)
        working_memory = None

    if working_memory is not None:
        memory_context = working_memory.prompt_fragment
        used_memory_records = working_memory.l3_memories
        memory_debug_meta = {
            "l1_count": working_memory.l1_count,
            "l2_count": working_memory.l2_count,
            "l3_count": working_memory.l3_count,
        }
    else:
        memory_context, used_memory_records = memory_service.build_context_with_records(
            user_id=identity.user_id,
            query=request.message,
        )
        memory_debug_meta = None

    assistant_chunks: list[str] = []
    used_tool_names: set[str] = set()
    tool_summaries: dict[str, str] = {}
    writer_explain: dict[str, object] | None = None

    try:
        start_event_data: dict[str, object] = {
            "session_id": identity.session_id,
            "user_id": identity.user_id,
        }
        if memory_debug_meta is not None:
            start_event_data["memory_layers"] = memory_debug_meta
        yield sse_event("start", start_event_data)

        with session_scope() as db:
            for agent_event in get_agent().execute_stream_events(
                request.message,
                thread_id=identity.thread_id,
                memory_context=memory_context,
                db=db,
                memory_service=memory_service,
                user_id=identity.user_id,
                session_id=identity.session_id,
            ):
                event_name = str(agent_event.get("event"))
                data = agent_event.get("data", {})
                if not isinstance(data, dict):
                    data = {}

                if event_name == "token":
                    content = str(data.get("content") or "")
                    if content:
                        assistant_chunks.append(content)
                    yield sse_event("token", data)
                    continue

                if event_name == "tool_status":
                    tool_name = str(data.get("tool_name") or "")
                    if tool_name:
                        used_tool_names.add(tool_name)
                        summary = str(data.get("summary") or "")
                        if summary:
                            tool_summaries[tool_name] = summary
                    yield sse_event("tool_status", data)
                    continue

                if event_name == "agent_done":
                    if data.get("assignee") == "writer":
                        explain = data.get("explain")
                        if isinstance(explain, dict):
                            writer_explain = explain
                    yield sse_event("agent_done", data)
                    continue

                if event_name == "ask_user":
                    question = str(data.get("question") or "")
                    yield sse_event("ask_user", data)
                    if question and not _question_already_streamed(assistant_chunks, question):
                        token_content = f"{question}\n"
                        assistant_chunks.append(token_content)
                        yield sse_event("token", {"content": token_content})
                    break

                if event_name in {"supervisor_plan", "agent_dispatch"}:
                    yield sse_event(event_name, data)
                    continue

        assistant_message = "".join(assistant_chunks).strip() or None
        # 写入会话表 + 提取 L3（原有逻辑，不变）
        append_result = get_conversation_service().append_turn(
            user_id=identity.user_id,
            session_id=identity.session_id,
            user_message=request.message,
            assistant_message=assistant_message,
        )
        stored_records = memory_service.remember(
            user_id=identity.user_id,
            user_message=request.message,
            assistant_message=assistant_message,
        )

        # -------------------- Phase 2 新增：L1 写入 + L2 摘要触发 --------------------
        user_msg_id: str | None = None
        assistant_msg_id: str | None = None
        try:
            # append_turn 返回的可能是 ConversationDetail/带 messages；尝试从 messages 末尾拿 id
            if hasattr(append_result, "messages"):
                msgs = append_result.messages or []
                for m in reversed(msgs):
                    role = getattr(m, "role", None)
                    mid = getattr(m, "id", None)
                    if role == "assistant" and assistant_msg_id is None:
                        assistant_msg_id = mid
                    elif role == "user" and user_msg_id is None:
                        user_msg_id = mid
                    if user_msg_id and assistant_msg_id:
                        break
        except Exception:
            pass

        summary_triggered = False
        try:
            with session_scope() as db:
                _turn, summary_triggered = _orch().on_turn_finished(
                    db,
                    session_id=identity.session_id,
                    user_id=identity.user_id,
                    user_message=request.message,
                    assistant_message=assistant_message or "",
                    tool_calls=tool_summaries,
                    user_msg_id=user_msg_id,
                    assistant_msg_id=assistant_msg_id,
                )
        except Exception as exc:
            logger.warning("[chat_stream] L1/L2 写入失败（不影响主链路）：%s", exc)

        if writer_explain is not None:
            explain_done_data = dict(writer_explain)
        else:
            explain_done_data = {
                "capabilities": build_capabilities(used_tool_names, used_memory_records),
                "evidence": build_evidence(tool_summaries, used_memory_records),
                "timeline": [
                    {
                        "id": "understand",
                        "title": "理解需求",
                        "detail": "已识别您的出行规划需求",
                        "status": "done",
                    },
                    {
                        "id": "tools",
                        "title": "查询工具",
                        "detail": "已完成相关工具查询" if used_tool_names else "本次未调用外部查询工具",
                        "status": "done",
                    },
                    {
                        "id": "memory",
                        "title": "结合偏好",
                        "detail": f"使用了 L3 {len(used_memory_records)} 条历史偏好" if used_memory_records else "本次未使用长期偏好",
                        "status": "done",
                    },
                    {
                        "id": "answer",
                        "title": "生成建议",
                        "detail": "已生成面向本次需求的出行建议",
                        "status": "done",
                    },
                ],
                "memories_used": [memory_to_explain_item(record) for record in used_memory_records],
            }
        if memory_debug_meta is not None:
            explain_done_data["memory_layers"] = memory_debug_meta
        if summary_triggered:
            explain_done_data["memory_summary_auto_generated"] = True
        yield sse_event("explain_done", explain_done_data)

        done_data: dict[str, object] = {
            "session_id": identity.session_id,
            "user_id": identity.user_id,
            "stored_memory_count": len(stored_records),
        }
        if summary_triggered:
            done_data["memory_summary_auto_generated"] = True
        yield sse_event("done", done_data)
    except Exception as exc:
        logger.error(f"[chat_stream]流式响应失败：{str(exc)}", exc_info=True)
        error_msg = "旅行者 Agent暂时不可用，请稍后重试"
        if "Upstream service temporarily unavailable" in str(exc):
            error_msg = "上游服务暂时繁忙，请稍等片刻后重试"
        elif "APIError" in str(type(exc).__name__):
            error_msg = "AI 服务暂时不可用，请稍后重试"
        yield sse_event("error", {"message": error_msg})


app = FastAPI(
    title="旅行者 Agent API",
    description="基于 FastAPI 暴露 LangGraph Supervisor Agent 的聊天接口（含配置校验 + 工具健康状态）",
    version="0.2.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"
FRONTEND_ASSETS = FRONTEND_DIST / "assets"

if FRONTEND_DIST.exists():
    if FRONTEND_ASSETS.exists():
        app.mount(
            "/assets",
            StaticFiles(directory=FRONTEND_ASSETS),
            name="assets",
        )

    @app.get("/", include_in_schema=False)
    def frontend_index() -> FileResponse:
        """返回前端打包后的首页 HTML。"""
        return FileResponse(FRONTEND_DIST / "index.html")


@app.get("/api/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """健康检查聚合接口。"""
    tool_items = [item.to_dict() for item in check_all_tool_health()]
    all_tools_ok = all(item.get("ok", False) for item in tool_items)
    config_ok = _startup_validation.ok
    overall: Literal["ok", "degraded"] = "ok" if (config_ok and all_tools_ok) else "degraded"
    return HealthResponse(
        status=overall,
        config=_startup_validation.to_dict(),
        tools=tool_items,
        started_at=_SERVICE_STARTED_AT,
    )


@app.get("/api/tools/health", response_model=ToolHealthResponse)
def tools_health() -> ToolHealthResponse:
    """工具健康检查独立接口。"""
    tool_items = [item.to_dict() for item in check_all_tool_health()]
    all_ok = all(item.get("ok", False) for item in tool_items)
    return ToolHealthResponse(ok=all_ok, items=tool_items)


@app.post("/api/chat/stream")
def chat_stream(request: ChatRequest) -> StreamingResponse:
    """聊天流式接口（POST）。"""
    return StreamingResponse(
        stream_agent_response(request),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


class ConversationMessageResponse(BaseModel):
    """单条聊天消息的返回格式。"""
    id: str
    role: str
    content: str
    created_at: str


class ConversationSummaryResponse(BaseModel):
    """会话摘要返回格式。"""
    session_id: str
    user_id: str
    title: str
    created_at: str
    updated_at: str
    message_count: int


class ConversationDetailResponse(BaseModel):
    """会话详情返回格式。"""
    session_id: str
    user_id: str
    title: str
    created_at: str
    updated_at: str
    messages: list[ConversationMessageResponse]


class ConversationDeleteResponse(BaseModel):
    """删除会话的返回格式。"""
    deleted: bool


@app.get("/api/conversations", response_model=list[ConversationSummaryResponse])
def list_conversations(user_id: str) -> list[ConversationSummaryResponse]:
    """获取某个用户的所有会话列表。"""
    records = get_conversation_service().list_conversations(user_id=user_id)
    return [ConversationSummaryResponse(**record.__dict__) for record in records]


@app.get("/api/conversations/{session_id}", response_model=ConversationDetailResponse)
def get_conversation(session_id: str, user_id: str) -> ConversationDetailResponse:
    """获取某段会话的完整详情。"""
    record = get_conversation_service().get_conversation(
        user_id=user_id,
        session_id=session_id,
    )
    if record is None:
        raise HTTPException(status_code=404, detail="会话不存在")

    return ConversationDetailResponse(
        session_id=record.session_id,
        user_id=record.user_id,
        title=record.title,
        created_at=record.created_at,
        updated_at=record.updated_at,
        messages=[ConversationMessageResponse(**message.__dict__) for message in record.messages],
    )


@app.delete("/api/conversations/{session_id}", response_model=ConversationDeleteResponse)
def delete_conversation(session_id: str, user_id: str) -> ConversationDeleteResponse:
    """删除某段会话。"""
    return ConversationDeleteResponse(
        deleted=get_conversation_service().delete_conversation(
            user_id=user_id,
            session_id=session_id,
        )
    )


class MemoryItemResponse(BaseModel):
    """单条长期记忆记录的返回格式。"""
    id: str
    user_id: str
    type: str
    scope: str
    content: str
    confidence: float
    source: str
    created_at: str
    updated_at: str
    expires_at: str | None = None
    memory_key: str | None = None
    status: str = "active"
    lifecycle: str = "long_term"
    last_used_at: str | None = None
    write_policy: str = "auto"
    metadata: dict[str, object] = Field(default_factory=dict)


class MemoryUpdateRequest(BaseModel):
    """编辑长期记忆的请求格式。字段不传表示不修改。"""
    content: str | None = None
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    status: Literal["active", "paused", "archived"] | None = None
    lifecycle: Literal["long_term", "temporary", "single_trip"] | None = None
    expires_at: str | None = None
    metadata: dict[str, object] | None = None


class MemoryDeleteResponse(BaseModel):
    """删除单条记忆的返回格式。"""
    deleted: bool


class MemoryClearResponse(BaseModel):
    """清空某用户所有记忆的返回格式。"""
    deleted_count: int


class MemoryLayersResponse(BaseModel):
    """三层记忆调试面板响应。"""
    session_id: str
    user_id: str
    l1_count: int
    l2_count: int
    l3_count: int
    l1_turns: list[dict]
    l2_summaries: list[dict]
    l3_memories: list[dict]
    prompt_fragment: str


class SessionSummariesResponse(BaseModel):
    """某会话 L2 摘要列表响应。"""
    session_id: str
    user_id: str
    total: int
    items: list[dict]


@app.get("/api/memory/layers", response_model=MemoryLayersResponse)
def memory_get_layers(
    session_id: str,
    user_id: str,
    query: str | None = None,
) -> MemoryLayersResponse:
    """三层记忆调试面板：聚合展示 L1/L2/L3 当前数据 + 最终 prompt 片段。"""
    from db.base import session_scope  # noqa: E402
    with session_scope() as db:
        wm = _orch().build_working_memory(
            db,
            session_id=session_id,
            user_id=user_id,
            current_query=query,
        )
    return MemoryLayersResponse(
        session_id=session_id,
        user_id=user_id,
        l1_count=wm.l1_count,
        l2_count=wm.l2_count,
        l3_count=wm.l3_count,
        l1_turns=[t.__dict__ for t in wm.l1_turns],
        l2_summaries=[s.__dict__ for s in wm.l2_summaries],
        l3_memories=[m.__dict__ for m in wm.l3_memories],
        prompt_fragment=wm.prompt_fragment,
    )


@app.get("/api/memory/summaries", response_model=SessionSummariesResponse)
def memory_list_summaries(
    session_id: str,
    user_id: str,
    limit: int = 50,
) -> SessionSummariesResponse:
    """列出某会话的全部滚动摘要。"""
    from db.base import session_scope  # noqa: E402
    with session_scope() as db:
        items = _orch().summary_store.list_by_session(
            db, session_id, limit=max(1, min(limit, 500)), desc=False,
        )
    return SessionSummariesResponse(
        session_id=session_id,
        user_id=user_id,
        total=len(items),
        items=[s.__dict__ for s in items],
    )


@app.get("/api/memory", response_model=list[MemoryItemResponse])
def list_memories(user_id: str, limit: int = 20, active_only: bool = False) -> list[MemoryItemResponse]:
    """列出某个用户的长期记忆列表。"""
    records = get_memory_service().store.list_memories(user_id=user_id, limit=limit, active_only=active_only)
    return [MemoryItemResponse(**record.__dict__) for record in records]


@app.patch("/api/memory/{memory_id}", response_model=MemoryItemResponse)
def update_memory(memory_id: str, request: MemoryUpdateRequest) -> MemoryItemResponse:
    """编辑单条长期记忆（PATCH）。"""
    expires_at = request.expires_at
    if "expires_at" in request.model_fields_set and expires_at is None:
        expires_at = ""

    record = get_memory_service().store.update_memory(
        memory_id,
        content=request.content,
        confidence=request.confidence,
        status=request.status,
        lifecycle=request.lifecycle,
        expires_at=expires_at,
        metadata=request.metadata,
    )
    if record is None:
        raise HTTPException(status_code=404, detail="记忆不存在")
    return MemoryItemResponse(**record.__dict__)


@app.delete("/api/memory/{memory_id}", response_model=MemoryDeleteResponse)
def delete_memory(memory_id: str) -> MemoryDeleteResponse:
    """删除单条长期记忆。"""
    return MemoryDeleteResponse(deleted=get_memory_service().store.delete_memory(memory_id))


@app.delete("/api/memory", response_model=MemoryClearResponse)
def clear_memories(user_id: str) -> MemoryClearResponse:
    """清空某个用户的全部长期记忆。"""
    return MemoryClearResponse(deleted_count=get_memory_service().store.clear_user_memories(user_id))
