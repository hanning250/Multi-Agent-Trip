from __future__ import annotations

import json
from collections.abc import Iterator
from functools import lru_cache
from pathlib import Path
from typing import Literal

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from agent.react_agent import ReactAgent
from utils.logger_handler import logger


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, description="用户输入的聊天内容")
    session_id: str | None = Field(default=None, description="前端会话标识，当前版本仅透传")


class HealthResponse(BaseModel):
    status: Literal["ok"]


@lru_cache(maxsize=1)
def get_agent() -> ReactAgent:
    return ReactAgent()

def sse_event(event: str, data: dict[str, object]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def stream_agent_response(request: ChatRequest) -> Iterator[str]:
    try:
        yield sse_event("start", {"session_id": request.session_id})
        for chunk in get_agent().execute_stream(request.message):
            if chunk:
                yield sse_event("token", {"content": chunk})
        yield sse_event("done", {"session_id": request.session_id})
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
