from __future__ import annotations

import json
from collections.abc import Iterator
from functools import lru_cache
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from agent.react_agent import ReactAgent
from conversation.service import ConversationService
from memory.identity import resolve_conversation_identity
from memory.service import MemoryService
from utils.logger_handler import logger


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, description="用户输入的聊天内容")
    session_id: str | None = Field(default=None, description="会话标识，用于恢复当前会话的短期记忆")
    user_id: str | None = Field(default=None, description="用户标识，当前默认本地单用户，预留多用户隔离")


class HealthResponse(BaseModel):
    status: Literal["ok"]


@lru_cache(maxsize=1)
def get_agent() -> ReactAgent:
    return ReactAgent()


@lru_cache(maxsize=1)
def get_memory_service() -> MemoryService:
    return MemoryService()


@lru_cache(maxsize=1)
def get_conversation_service() -> ConversationService:
    return ConversationService()


def sse_event(event: str, data: dict[str, object]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def stream_agent_response(request: ChatRequest) -> Iterator[str]:
    identity = resolve_conversation_identity(
        session_id=request.session_id,
        user_id=request.user_id,
    )
    memory_service = get_memory_service()
    memory_context = memory_service.build_context(
        user_id=identity.user_id,
        query=request.message,
    )
    assistant_chunks: list[str] = []

    try:
        yield sse_event(
            "start",
            {
                "session_id": identity.session_id,
                "user_id": identity.user_id,
            },
        )
        for chunk in get_agent().execute_stream(
            request.message,
            thread_id=identity.thread_id,
            memory_context=memory_context,
        ):
            if chunk:
                assistant_chunks.append(chunk)
                yield sse_event("token", {"content": chunk})

        assistant_message = "".join(assistant_chunks).strip() or None
        get_conversation_service().append_turn(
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

        yield sse_event(
            "done",
            {
                "session_id": identity.session_id,
                "user_id": identity.user_id,
                "stored_memory_count": len(stored_records),
            },
        )
    except Exception as exc:
        logger.error(f"[chat_stream]流式响应失败：{str(exc)}", exc_info=True)
        yield sse_event("error", {"message": "智能客服暂时不可用，请稍后重试"})


app = FastAPI(
    title="旅行者 Agent API",
    description="基于 FastAPI 暴露 LangGraph ReAct Agent 的聊天接口",
    version="0.1.0",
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
        return FileResponse(FRONTEND_DIST / "index.html")


@app.get("/api/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok")


@app.post("/api/chat/stream")
def chat_stream(request: ChatRequest) -> StreamingResponse:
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
    id: str
    role: str
    content: str
    created_at: str


class ConversationSummaryResponse(BaseModel):
    session_id: str
    user_id: str
    title: str
    created_at: str
    updated_at: str
    message_count: int


class ConversationDetailResponse(BaseModel):
    session_id: str
    user_id: str
    title: str
    created_at: str
    updated_at: str
    messages: list[ConversationMessageResponse]


class ConversationDeleteResponse(BaseModel):
    deleted: bool


@app.get("/api/conversations", response_model=list[ConversationSummaryResponse])
def list_conversations(user_id: str) -> list[ConversationSummaryResponse]:
    records = get_conversation_service().list_conversations(user_id=user_id)
    return [ConversationSummaryResponse(**record.__dict__) for record in records]


@app.get("/api/conversations/{session_id}", response_model=ConversationDetailResponse)
def get_conversation(session_id: str, user_id: str) -> ConversationDetailResponse:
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
    return ConversationDeleteResponse(
        deleted=get_conversation_service().delete_conversation(
            user_id=user_id,
            session_id=session_id,
        )
    )


class MemoryItemResponse(BaseModel):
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


class MemoryDeleteResponse(BaseModel):
    deleted: bool


class MemoryClearResponse(BaseModel):
    deleted_count: int


@app.get("/api/memory", response_model=list[MemoryItemResponse])
def list_memories(user_id: str, limit: int = 20) -> list[MemoryItemResponse]:
    records = get_memory_service().store.list_memories(user_id=user_id, limit=limit)
    return [MemoryItemResponse(**record.__dict__) for record in records]


@app.delete("/api/memory/{memory_id}", response_model=MemoryDeleteResponse)
def delete_memory(memory_id: str) -> MemoryDeleteResponse:
    return MemoryDeleteResponse(deleted=get_memory_service().store.delete_memory(memory_id))


@app.delete("/api/memory", response_model=MemoryClearResponse)
def clear_memories(user_id: str) -> MemoryClearResponse:
    return MemoryClearResponse(deleted_count=get_memory_service().store.clear_user_memories(user_id))
