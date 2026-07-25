"""
后端 API 主入口文件
功能：基于 FastAPI 框架搭建 Web 服务，向外暴露聊天接口，把 LangGraph ReAct Agent 的能力提供给前端页面调用
核心流程：
    1. 接收前端发来的用户消息
    2. 通过 MemoryService 构建用户记忆上下文
    3. 调用 ReactAgent 流式生成 AI 回复
    4. 把对话消息存入会话历史，把用户偏好存入长期记忆
    5. 以 SSE（Server-Sent Events）流式格式把回复返回给前端
"""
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

# ============================================================
# 【关键：先配置校验，再导入任何重组件】
# ============================================================
# 顺序很重要：
#   1. config_handler 被 config_validator 间接导入时 → 最先执行 load_dotenv(.env)
#   2. config_validator.validate_all_configs() → 读 os.environ 做静态校验
#   3. 只有校验通过（LLM 必需项未缺失），才继续往下 import ReactAgent / MemoryService
#      等重组件，避免在 import 阶段就因为缺配置崩溃
# ============================================================
from utils.config_validator import validate_all_configs
from utils.logger_handler import logger

# ---------- 步骤 1：启动配置校验（fail-fast：LLM 缺配置直接 sys.exit） ----------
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

# ---------- 步骤 2：校验通过后，再导入重组件 ----------
# ReactAgent → agent_tools → RagSummarizeService（懒加载）、model.factory（模块级单例）
# MemoryService / ConversationService 都是在 get_xxx() 时才真正做初始化
from agent.react_agent import ReactAgent  # noqa: E402  (故意延迟导入)
from agent.tools.tool_health import check_all_tool_health  # noqa: E402
from conversation.service import ConversationService  # noqa: E402
from memory.identity import resolve_conversation_identity  # noqa: E402
from memory.service import MemoryService  # noqa: E402
from memory.types import MemoryRecord  # noqa: E402

from db.base import init_db, validate_db_connection
init_db()
validate_db_connection()
logger.info("[数据库] MySQL 连接已初始化")


class ChatRequest(BaseModel):
    """
    聊天请求的数据格式定义
    对应前端 POST /api/chat/stream 接口时提交的 JSON 数据结构

    属性说明：
        message:    用户输入的聊天内容（不能为空字符串，最小长度 1）
        session_id: 会话标识，前端用于恢复当前会话（例如刷新页面后继续同一段对话）
                    传 None 时后端会自动生成一个新的 session_id
        user_id:    用户标识，当前项目默认是本地单用户模式
                    预留此字段，方便将来扩展为多用户隔离（每个用户有独立的记忆和会话）
    """
    message: str = Field(..., min_length=1, description="用户输入的聊天内容")
    session_id: str | None = Field(default=None, description="会话标识，用于恢复当前会话的短期记忆")
    user_id: str | None = Field(default=None, description="用户标识，当前默认本地单用户，预留多用户隔离")


class HealthResponse(BaseModel):
    """
    健康检查接口的返回数据格式
    用于前端或运维人员快速判断后端服务是否正常启动

    字段说明：
        status         : 服务整体状态，ok=可正常接收请求，degraded=部分工具不可用但仍可聊天
        config         : 配置校验结果（是否缺少 API Key 等）
        tools          : 各工具本地健康状态（RAG/天气/交通等是否初始化完成）
        started_at     : 服务启动时间（ISO 格式）
    """
    status: Literal["ok", "degraded"]
    config: dict[str, object]
    tools: list[dict[str, object]]
    started_at: str


class ToolHealthResponse(BaseModel):
    """
    工具健康检查接口的返回格式（单独暴露，便于监控工具只扫工具这一项）。
    """
    ok: bool
    items: list[dict[str, object]]


@lru_cache(maxsize=1)
def get_agent() -> ReactAgent:
    """
    用单例模式创建并返回 ReAct Agent 实例
    为什么用 @lru_cache：
        - Agent 初始化比较耗时（要加载 LLM、向量库等）
        - 整个服务进程只需要一个 Agent 实例即可，所有请求共用
        - maxsize=1 保证返回的始终是同一个实例（单例效果）
    """
    return ReactAgent()


@lru_cache(maxsize=1)
def get_memory_service() -> MemoryService:
    """
    用单例模式创建并返回记忆服务实例
    记忆服务负责：从对话中提取用户偏好 → 存入 SQLite → 下次对话时检索相关记忆
    """
    return MemoryService()


@lru_cache(maxsize=1)
def get_conversation_service() -> ConversationService:
    """
    用单例模式创建并返回会话服务实例
    会话服务负责：把每一轮的「用户消息 + AI 回复」以 JSON 文件形式保存下来
    前端可以查看历史会话列表、进入某段会话查看详细消息、删除会话
    """
    return ConversationService()


def sse_event(event: str, data: dict[str, object]) -> str:
    """
    把事件名和数据包装成符合 SSE（Server-Sent Events）协议的字符串格式
    SSE 是前端实现流式打字机效果的关键：后端一次只吐一小段文字，前端逐段追加显示

    SSE 格式规范：
        - 每一行以 "key: value" 形式书写
        - event 指定事件名（前端通过 eventSource.addEventListener 监听）
        - data 指定事件携带的 JSON 数据，必须是字符串
        - 两个事件之间用一个空行分隔（末尾两个 \n）

    参数：
        event: 事件名称，目前使用的事件有：start / token / done / error
        data:  事件对应的业务数据字典，会被序列化为 JSON 字符串

    返回：符合 SSE 协议的字符串
    """
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"



_TOOL_EXPLAIN_LABELS = {
    "rag_summarize": ("旅行知识库", "检索旅行攻略与知识库资料"),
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


def stream_agent_response(request: ChatRequest) -> Iterator[str]:
    """
    核心业务逻辑：流式调用 Agent 生成回复，并持久化对话和记忆
    返回一个字符串迭代器，每个被 yield 出来的字符串都是一段 SSE 消息

    整体步骤：
        1. 根据 session_id / user_id 解析用户身份，若为空则自动生成
        2. 从长期记忆中检索与当前问题相关的用户偏好，拼成上下文
        3. 发送 start 事件，告诉前端：流式响应开始了
        4. 逐个 yield Agent 返回的文字片段（即打字机效果的每一个 token）
        5. Agent 全部输出完后，把这一轮对话保存到 JSON 会话文件
        6. 从这一轮对话中提取用户偏好，写入 SQLite 长期记忆库
        7. 发送 done 事件，告诉前端：这一轮结束了

    参数：
        request: 前端发来的聊天请求对象，包含用户消息、会话 ID、用户 ID
    """
    identity = resolve_conversation_identity(
        session_id=request.session_id,
        user_id=request.user_id,
    )
    memory_service = get_memory_service()
    memory_context, used_memory_records = memory_service.build_context_with_records(
        user_id=identity.user_id,
        query=request.message,
    )
    assistant_chunks: list[str] = []
    used_tool_names: set[str] = set()
    tool_summaries: dict[str, str] = {}

    try:
        yield sse_event(
            "start",
            {
                "session_id": identity.session_id,
                "user_id": identity.user_id,
            },
        )

        for agent_event in get_agent().execute_stream_events(
            request.message,
            thread_id=identity.thread_id,
            memory_context=memory_context,
        ):
            event_name = str(agent_event.get("event"))
            data = agent_event.get("data", {})

            if event_name == "token" and isinstance(data, dict):
                content = str(data.get("content") or "")
                if content:
                    assistant_chunks.append(content)
                    yield sse_event("token", {"content": content})
                continue

            if event_name == "tool_status" and isinstance(data, dict):
                tool_name = str(data.get("tool_name") or "")
                if tool_name:
                    used_tool_names.add(tool_name)
                    summary = str(data.get("summary") or "")
                    if summary:
                        tool_summaries[tool_name] = summary
                yield sse_event("tool_status", data)
                continue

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
            "explain_done",
            {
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
                        "detail": f"使用了 {len(used_memory_records)} 条相关历史偏好" if used_memory_records else "本次未使用历史偏好",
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
            },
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
        # 任何异常都统一包装成 SSE error 事件返回给前端
        # 这样前端不会因为报错而断开连接，用户也能看到友好的错误提示
        logger.error(f"[chat_stream]流式响应失败：{str(exc)}", exc_info=True)
        error_msg = "旅行者 Agent暂时不可用，请稍后重试"
        if "Upstream service temporarily unavailable" in str(exc):
            error_msg = "上游服务暂时繁忙，请稍等片刻后重试"
        elif "APIError" in str(type(exc).__name__):
            error_msg = "AI 服务暂时不可用，请稍后重试"
        yield sse_event("error", {"message": error_msg})


# ==================== FastAPI 应用初始化 ====================
app = FastAPI(
    title="旅行者 Agent API",
    description="基于 FastAPI 暴露 LangGraph ReAct Agent 的聊天接口（含配置校验 + 工具健康状态）",
    version="0.2.0",
)

# 添加 CORS（跨域）中间件
# 因为前端 Vite 开发服务器运行在 5173 端口，后端运行在另一个端口
# 如果不加 CORS 配置，浏览器会阻止前端请求后端接口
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

# 计算项目根目录路径
# Path(__file__).resolve() 拿到当前 main.py 文件的绝对路径
# parents[1] 往上两级（从 backend 目录回到项目根）
PROJECT_ROOT = Path(__file__).resolve().parents[1]
FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"
FRONTEND_ASSETS = FRONTEND_DIST / "assets"

# 如果前端已经打包（npm run build 会生成 dist 目录），就直接挂载静态文件
# 这样启动后端后，访问根路径 "/" 就能看到前端页面，不需要再单独启动前端服务
if FRONTEND_DIST.exists():
    if FRONTEND_ASSETS.exists():
        app.mount(
            "/assets",
            StaticFiles(directory=FRONTEND_ASSETS),
            name="assets",
        )

    @app.get("/", include_in_schema=False)
    def frontend_index() -> FileResponse:
        """返回前端打包后的首页 HTML"""
        return FileResponse(FRONTEND_DIST / "index.html")


# ==================== HTTP 接口定义 ====================

@app.get("/api/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """
    健康检查接口（已扩展为聚合接口）

    返回三大块信息：
        1. status  : 整体服务状态，ok=所有工具健康，degraded=部分工具异常但聊天仍可用
        2. config  : 启动时配置校验结果（LLM/天气/交通/RAG 四组，含 error/warning 列表）
        3. tools   : 各工具本地健康快照（是否初始化、配置是否存在）
        4. started_at : 服务启动时间，用于判断是否经历了重启

    用法：
        - 浏览器直接访问 http://后端地址/api/health 查看完整报告
        - 运维监控脚本可通过 status!="ok" 触发告警
    """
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
    """
    工具健康检查独立接口（轻量版，便于监控系统只关心工具可用性时调用）

    返回：
        ok    : 所有注册工具都健康时为 True，有任一工具异常为 False
        items : 每个工具的详细检查结果（tool 名称 / ok 布尔值 / message 说明）
    """
    tool_items = [item.to_dict() for item in check_all_tool_health()]
    all_ok = all(item.get("ok", False) for item in tool_items)
    return ToolHealthResponse(ok=all_ok, items=tool_items)


@app.post("/api/chat/stream")
def chat_stream(request: ChatRequest) -> StreamingResponse:
    """
    聊天流式接口（POST）
    这是前端主要调用的接口：用户输入一句话 → 后端以 SSE 流式返回 AI 回复

    media_type="text/event-stream"：告诉浏览器这是 SSE 格式的响应
    三个 header 是配合 Nginx 等反向代理用的，防止流式响应被代理服务器缓冲成一大段才吐给前端
    """
    return StreamingResponse(
        stream_agent_response(request),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


# ==================== 以下是「历史会话管理」接口的返回数据结构 ====================

class ConversationMessageResponse(BaseModel):
    """单条聊天消息的返回格式"""
    id: str
    role: str
    content: str
    created_at: str


class ConversationSummaryResponse(BaseModel):
    """会话摘要（用于会话列表页，只显示标题、时间、消息数量，不显示每条消息内容）"""
    session_id: str
    user_id: str
    title: str
    created_at: str
    updated_at: str
    message_count: int


class ConversationDetailResponse(BaseModel):
    """会话详情（进入某个会话后使用，返回完整的消息列表）"""
    session_id: str
    user_id: str
    title: str
    created_at: str
    updated_at: str
    messages: list[ConversationMessageResponse]


class ConversationDeleteResponse(BaseModel):
    """删除会话的返回格式"""
    deleted: bool


@app.get("/api/conversations", response_model=list[ConversationSummaryResponse])
def list_conversations(user_id: str) -> list[ConversationSummaryResponse]:
    """
    获取某个用户的所有会话列表（GET）
    参数 user_id 通过 URL 查询参数传入：/api/conversations?user_id=xxx
    按会话最后更新时间倒序排列，最新的对话排在最前面
    """
    records = get_conversation_service().list_conversations(user_id=user_id)
    return [ConversationSummaryResponse(**record.__dict__) for record in records]


@app.get("/api/conversations/{session_id}", response_model=ConversationDetailResponse)
def get_conversation(session_id: str, user_id: str) -> ConversationDetailResponse:
    """
    获取某段会话的完整详情（GET）
    参数：
        session_id: 放在 URL 路径里，例如 /api/conversations/abc123
        user_id:    放在 URL 查询参数里，用于校验用户是否有权查看这段会话
    如果会话不存在就返回 404 错误
    """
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
    """
    删除某段会话（DELETE）
    会把对应的 JSON 文件从磁盘上删除，删除后的会话无法恢复
    """
    return ConversationDeleteResponse(
        deleted=get_conversation_service().delete_conversation(
            user_id=user_id,
            session_id=session_id,
        )
    )


# ==================== 以下是「长期记忆管理」接口的返回数据结构 ====================

class MemoryItemResponse(BaseModel):
    """单条长期记忆记录的返回格式"""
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
    """删除单条记忆的返回格式"""
    deleted: bool


class MemoryClearResponse(BaseModel):
    """清空某用户所有记忆的返回格式，deleted_count 表示一共删掉了多少条"""
    deleted_count: int


@app.get("/api/memory", response_model=list[MemoryItemResponse])
def list_memories(user_id: str, limit: int = 20, active_only: bool = False) -> list[MemoryItemResponse]:
    """
    列出某个用户的长期记忆列表（GET）
    参数：
        user_id: 用户 ID
        limit:   最多返回多少条，默认 20 条，防止数据太多影响页面渲染
        active_only: 是否只查看会被 Agent 使用的 active 记忆，默认 False 便于治理全部记忆
    """
    records = get_memory_service().store.list_memories(user_id=user_id, limit=limit, active_only=active_only)
    return [MemoryItemResponse(**record.__dict__) for record in records]


@app.patch("/api/memory/{memory_id}", response_model=MemoryItemResponse)
def update_memory(memory_id: str, request: MemoryUpdateRequest) -> MemoryItemResponse:
    """
    编辑单条长期记忆（PATCH）
    支持修改内容、置信度、状态、生命周期、过期时间和治理元数据。
    状态说明：active=参与检索，paused=暂停使用，archived=归档保留。
    """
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
    """
    删除单条长期记忆（DELETE）
    用 memory_id 精确匹配删除
    """
    return MemoryDeleteResponse(deleted=get_memory_service().store.delete_memory(memory_id))


@app.delete("/api/memory", response_model=MemoryClearResponse)
def clear_memories(user_id: str) -> MemoryClearResponse:
    """
    清空某个用户的全部长期记忆（DELETE）
    用于调试或用户主动「清除所有偏好」场景
    """
    return MemoryClearResponse(deleted_count=get_memory_service().store.clear_user_memories(user_id))
