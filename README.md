<div align="center">

# 畅游中国 · LangGraph Trip ReactAgent

**基于 LangGraph + ReAct 范式 + 混合 RAG 检索的国内旅行规划智能助手**

![Python](https://img.shields.io/badge/Python-3.10+-blue)
&nbsp;
![LangChain](https://img.shields.io/badge/LangChain-0.3-green)
&nbsp;
![LangGraph](https://img.shields.io/badge/LangGraph-0.2-orange)
&nbsp;
![FastAPI](https://img.shields.io/badge/FastAPI-0.139-009688)
&nbsp;
![React](https://img.shields.io/badge/React-latest-61DAFB)
&nbsp;
![License](https://img.shields.io/badge/License-MIT-yellow)

</div>

---

## 项目简介

基于 **LangGraph** 实现的 **ReAct（Reasoning + Acting）Agent**，面向国内旅行规划场景。系统通过混合 RAG 检索（向量 + BM25 + RRF 融合 + Rerank 重排）+ 多工具调用（天气 / 火车票 / 日期 / 知识库 / 工具健康）+ 用户长期记忆，自主推理并给出可执行的中文旅行建议；前端基于 React + TypeScript + Vite 构建，通过 SSE 流式展示 Agent 的回答与工具执行链路，并内置 RAG 检索与生成质量评估套件（Hit@K / MRR@K / Recall@K + faithfulness / answer_relevancy 等 Judge LLM 指标）。

## 效果展示

<div align="center">

<img src="DemoImage/1.jpg" alt="整体界面" width="90%">

*图1. 整体界面 — 历史会话侧栏 + 流式聊天 + 可解释面板，以「迪士尼门票」RAG 问答为例*

&nbsp;

<img src="DemoImage/3.jpg" alt="多轮对话与多工具调用" width="90%">

*图2. 多轮对话 — 先查天气、再查火车票，Agent 自主调用日期工具 + 交通工具有序完成任务*

&nbsp;

<img src="DemoImage/2.jpg" alt="可解释面板详情" width="70%">

*图3. 可解释面板 — 工具状态 / 本次使用能力 / 依据与记忆偏好（含"喜欢节奏慢的旅行"等长期记忆）*

&nbsp;

<img src="DemoImage/4.jpg" alt="后端调试日志" width="90%">

*图4. 后端日志 — middleware → Agent → tool_runtime 全链路日志，配合可解释面板实现端到端可观测*

&nbsp;

</div>

## 技术架构

<div align="center">

```
                ┌──────────────────────────────┐
                │   前端 React + TypeScript      │
                │  聊天 / 会话侧栏 / 可解释面板   │
                └──────────────┬───────────────┘
                               │ SSE (text/event-stream)
                               ▼
┌──────────────────────────────────────────────────────┐
│                FastAPI 后端 (backend/main.py)          │
│  /api/chat/stream · /api/health · /api/tools/health   │
│  /api/conversations · /api/memory                     │
└──────────────┬────────────────────────┬──────────────┘
               │                        │
               ▼                        ▼
┌──────────────────────────┐   ┌────────────────────────┐
│      ReAct Agent         │   │   记忆 & 会话持久化       │
│  (agent/react_agent.py)  │   │  MemoryService           │
│                          │   │  ConversationService      │
│  Thought → Action →      │   │  MySQL（已锁定，无回退）  │
│  Observation 循环         │   └────────────────────────┘
└─────┬──────────┬──────────┘
      │          │
      ▼          ▼
┌──────────┐  ┌─────────────────────────────────────┐
│  Tools   │  │       Hybrid RAG 检索链路              │
│ 天气/车次 │  │  Vector(Chroma) + BM25(jieba)         │
│ 日期/健康 │  │     ↓ RRF 融合 + 去重                  │
│          │  │     ↓ Rerank(qwen3-rerank)             │
│          │  │     ↓ ScoreGuard 阈值过滤              │
│          │  │     ↓ ContextBudget 上下文裁剪          │
└──────────┘  └─────────────────────────────────────┘
```

</div>

### 核心特性

| 特性 | 说明 |
|---|---|
| **ReAct 范式** | 基于 `langgraph.prebuilt.create_react_agent`，Thought → Action → Observation 自主循环（依赖 LangGraph 默认 `recursion_limit` 上限，未额外约束工具调用次数） |
| **混合 RAG 检索** | Chroma 向量召回 + BM25 关键词召回 → RRF 融合 → DashScope Rerank 重排 → ScoreGuard 阈值过滤 → 上下文预算裁剪 |
| **多工具调用** | 旅行知识库 RAG / 和风天气 / 阿里云火车票 / 系统日期 / 工具健康检查，Agent 按需自动选择 |
| **用户长期记忆** | 规则式提取偏好/约束/经历（非 LLM），按 user_id 隔离，含敏感词过滤与生命周期治理，下次对话自动注入相关记忆上下文 |
| **会话管理** | 历史会话列表 / 进入查看 / 删除，统一持久化到 MySQL |
| **配置驱动 + 校验** | LLM 配置缺失阻断启动（error），天气/交通/RAG 缺失降级告警（warning），`/api/health` 聚合暴露 |
| **流式输出协议** | SSE 推送 6 种事件：`start` / `token` / `tool_status` / `explain_done` / `done` / `error`，思考过程不暴露给前端 |
| **可解释面板** | 实时展示能力矩阵、证据来源、推理时间线、使用的记忆条目；支持「本次忽略 / 以后暂停 / 编辑」记忆修正交互 |
| **失败兜底** | ChatOpenAI `max_retries=3` 抗上游抖动，Rerank API 异常自动回退 RRF 顺序（`rerank.fail_open=true`） |
| **RAG 评估套件** | 内置检索指标（Hit@K / MRR@K / Recall@K）+ 生成指标（faithfulness / answer_relevancy / context_precision / context_recall，Judge LLM 打分） |

## 技术栈

| 层级 | 技术 |
|---|---|
| LLM | OpenAI 兼容协议（自定义代理）+ DashScope Embedding/Rerank |
| Agent 框架 | LangChain 0.3 + LangGraph 0.2 |
| 向量数据库 | Chroma 0.5（持久化） |
| 混合检索 | rank-bm25 + jieba 分词 + RRF 融合 + qwen3-rerank 重排 |
| 后端 | FastAPI + Uvicorn + Pydantic v2 + SSE |
| 前端 | React（latest） + TypeScript + Vite |
| 持久化 | SQLAlchemy 2.x + Alembic + MySQL |
| 文档处理 | VLM (qwen-vl-ocr) + PyMuPDF + RecursiveCharacterTextSplitter（`parser_version=2.0`，已移除 PP-Structure） |
| 配置 | YAML 驱动（`config/rag.yml`、`config/chroma.yml`、`config/prompts.yml`） |

## 快速开始

### 环境要求

- **Python** ≥ 3.10
- **Node.js** ≥ 18（前端构建用）
- **OpenAI 兼容 API Key**（必需，阻断启动）
- **DashScope API Key**（RAG Embedding + Rerank，缺失会降级告警）
- **和风天气 API Key**（可选，缺失则天气工具不可用）
- **阿里云火车票 AppCode**（可选，缺失则交通工具不可用）
- **MySQL**（必需，用于会话与记忆持久化）

### 1. 克隆仓库

```bash
git clone <your-repo-url>
cd LangGraph-Trip-ReactAgent
```

### 2. 安装依赖

```bash
# 后端 Python 依赖
pip install -r requirements.txt

# 前端依赖
cd frontend
npm install
cd ..
```

### 3. 配置环境变量

复制 `.env.example` 为 `.env`，按需填写：

```bash
cp .env.example .env
```

```env
# 必需：LLM 聊天模型（缺失会阻断启动）
OPENAI_API_KEY=your-openai-compatible-key
OPENAI_BASE_URL=https://api.openai.com/v1

# 必需：向量嵌入 + Rerank
DASHSCOPE_API_KEY=your-dashscope-key
DASHSCOPE_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
DASHSCOPE_RERANK_ENDPOINT=https://dashscope.aliyuncs.com/api/v1/services/rerank/text-rerank
COMPATIBLE_RERANK_ENDPOINT=

# 可选：天气 / 交通
WEATHER_API_KEY=your-qweather-key
WEATHER_API_HOST=devapi.qweather.com
ALIYUN_TRAIN_APPCODE=your-aliyun-appcode

# 必需：MySQL（会话与记忆持久化，项目已锁定 MySQL，不支持 JSON/SQLite 回退）
DATABASE_TYPE=mysql
MYSQL_HOST=localhost
MYSQL_PORT=3306
MYSQL_USER=root
MYSQL_PASSWORD=your-password
MYSQL_DATABASE=langgraph_trip
```

> 前端如需指向非默认后端，可在 `frontend/.env` 中设置 `VITE_API_BASE_URL=http://your-host:8000`。

### 4. 初始化数据库（首次运行）

在 MySQL 中创建好 `MYSQL_DATABASE` 指定的库后，执行 Alembic 迁移建表：

```bash
alembic upgrade head
```

迁移会创建 3 张表：`chat_sessions` / `chat_messages` / `memories`（含全部索引与外键）。

### 5. 初始化知识库（首次运行）

将旅行资料（txt / pdf）放入 `data/` 目录后执行：

```bash
python -m rag.vector_store
```

脚本会自动加载文档、分块、向量化并写入 Chroma 持久化库，已索引的文件通过 MD5 去重跳过。

### 6. 启动服务

**开发模式（前后端分离）**

```bash
# 终端 1：后端
uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000

# 终端 2：前端
cd frontend
npm run dev
```

浏览器访问 http://localhost:5173

**生产模式（前端打包后由后端托管）**

```bash
cd frontend && npm run build && cd ..
uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

浏览器访问 http://localhost:8000

### 7. 验证运行

- 访问 http://localhost:8000/api/health 查看配置与工具健康聚合报告
- 访问 http://localhost:8000/api/tools/health 查看轻量工具健康状态
- 在聊天框输入测试问题：
  - *北京到上海的高铁有哪几趟？*（工具调用 + RAG）
  - *冬天去东北穿什么衣服？*（RAG 知识库问答）
  - *明天杭州天气怎么样？*（日期工具 + 天气工具）

## 项目结构

```
LangGraph-Trip-ReactAgent/
│
├── agent/                          # Agent 核心
│   ├── react_agent.py              #   ReAct Agent 主逻辑（流式执行 + 事件输出）
│   └── tools/
│       ├── agent_tools.py          #   工具注册（@tool 装饰器 + 懒加载）
│       ├── Weather_Tool.py         #   和风天气查询
│       ├── Traffic_Tool.py         #   阿里云火车票查询
│       ├── middleware.py           #   系统提示词 + 记忆注入中间件
│       ├── tool_health.py          #   工具健康检查注册中心
│       ├── tool_runtime.py         #   工具运行时状态
│       └── http_retry.py            #   HTTP 请求重试封装
│
├── rag/                            # 混合 RAG 检索
│   ├── hybrid_retriever.py         #   检索编排器（双路召回 → 融合 → 重排 → 过滤）
│   ├── vector_store.py             #   Chroma 向量库 · 文档加载 · MD5 去重
│   ├── bm25_retriever.py           #   BM25 关键词召回（jieba 分词）
│   ├── fusion.py                   #   RRF 倒数排名融合 + 去重
│   ├── reranker.py                 #   DashScope Rerank HTTP 客户端（BaseRerankerClient 抽象）
│   ├── score_guard.py              #   相关性阈值过滤 + 兜底策略
│   ├── context_budget.py           #   上下文 Token 预算裁剪
│   ├── rag_service.py              #   RAG 检索 → LLM 总结服务
│   ├── document_registry.py        #   文档注册表
│   ├── document_normalizer.py      #   文档清洗 + chunk 元数据绑定（NFKC / 页码噪声 / chunk_hash）
│   └── types.py                    #   RetrievalCandidate 等数据类型
│
├── memory/                         # 用户长期记忆（规则式提取 + 治理策略）
│   ├── service.py                  #   记忆服务（提取/检索/注入）
│   ├── context_builder.py          #   记忆上下文构建
│   ├── extractor.py                #   规则式偏好/约束/经历抽取（关键词标记，非 LLM）
│   ├── retriever.py                #   记忆检索
│   ├── policy.py                   #   治理策略（敏感词过滤 / confidence 阈值 / 生命周期推断）
│   ├── identity.py                 #   会话身份解析（thread_id = user_id:session_id）
│   ├── mysql_store.py              #   MySQL 存储
│   └── types.py                    #   MemoryRecord 数据类型
│
├── conversation/                   # 会话历史管理
│   ├── service.py                  #   会话服务
│   ├── mysql_store.py              #   MySQL 存储
│   └── types.py                    #   会话数据类型
│
├── db/                             # 数据库层
│   ├── base.py                     #   SQLAlchemy 连接 + 初始化
│   └── models.py                   #   ORM 模型（chat_sessions / chat_messages / memories）
│
├── migrations/                     # Alembic 数据库迁移（初始迁移建 3 张表）
├── backend/
│   └── main.py                     # FastAPI 入口（聊天/健康/会话/记忆接口）
│
├── frontend/                       # React + TypeScript 前端
│   ├── src/
│   │   ├── App.tsx                 #   应用主组件（SSE 事件分发 / 记忆修正交互）
│   │   ├── api/                    #   后端接口封装（chat/conversation/memory）
│   │   ├── components/             #   聊天窗口/输入框/会话侧栏/可解释面板/消息气泡
│   │   └── types.ts                #   前端类型定义
│   ├── package.json
│   └── vite.config.ts
│
├── eval/                           # RAG 评估套件
│   ├── datasets/rag_eval.jsonl     #   评估数据集（question/expected_sources/answer_points）
│   ├── reports/                    #   评估报告产物（CSV + Markdown）
│   ├── metrics.py                  #   检索指标（Hit@K / MRR@K / Recall@K）
│   ├── generation_metrics.py       #   生成指标（Judge LLM 打分）
│   ├── run_retrieval_eval.py       #   检索评估脚本入口
│   └── run_generation_eval.py      #   生成评估脚本入口
│
├── model/
│   └── factory.py                  # 模型工厂（ChatOpenAI + OpenAIEmbeddings）
│
├── config/                         # YAML 配置
│   ├── rag.yml                     #   LLM / RAG / 检索 / 融合 / 重排参数
│   ├── chroma.yml                  #   Chroma 持久化路径与分块参数
│   └── prompts.yml                 #   提示词模板路径
│
├── prompts/                        # 提示词模板
│   ├── main_prompt.txt             #   主 System Prompt（旅行规划助手）
│   └── rag_summarize.txt           #   RAG 总结 Prompt
│
├── utils/                          # 工具函数
│   ├── config_handler.py           #   YAML 配置加载 + .env 注入
│   ├── config_validator.py         #   配置校验（error/warning 两级）
│   ├── file_handler.py             #   文件解析（PDF/TXT）
│   ├── logger_handler.py           #   日志管理
│   ├── path_tool.py                #   路径工具
│   └── prompt_loader.py            #   提示词加载
│
├── data/                           # 知识库文档（旅行攻略 / 交通 / 安全 / 门票等）
├── .env.example                    # 环境变量模板
├── alembic.ini                     # Alembic 配置
├── requirements.txt
└── README.md
```

## 配置说明

项目通过 `config/` 目录下的 YAML 文件统一管理配置，启动时通过 `utils/config_validator.py` 执行两级校验：

| 文件 | 说明 |
|---|---|
| `rag.yml` | LLM 模型名称 / 上下文窗口 / 最大输出 token；RAG 上下文预算与 top_k；检索模式（hybrid/vector/bm25）+ 四级 Top-K（`vector_top_k`/`bm25_top_k`/`fusion_top_k`/`final_top_k`）；BM25 分词；RRF 融合（`rrf_k`）；Rerank（`provider`/`model`/`min_score`/`fail_open`/`timeout_seconds`）；ScoreGuard 兜底策略（`empty_safe`/`fallback_rrf` + `fallback_count`） |
| `chroma.yml` | Chroma 持久化路径与 collection、分块（`chunk_size`/`chunk_overlap`/`separators`）、检索 k、支持的文件类型、文档注册表 SQLite 路径（`registry_db_path`）、VLM OCR 配置块（`vlm.model_name=qwen-vl-ocr`）、`parser_version` / `embedding_version` |
| `prompts.yml` | 各场景提示词模板文件路径（`main_prompt_path` / `rag_summarize_prompt_path`） |

**默认关键值**：`llm.model_name=gpt-5.5` · `llm.context_window=128000` · `rag.max_context_tokens=12000` · `retrieval.mode=hybrid` · `rerank.model=qwen3-rerank` · `rerank.min_score=0.45` · `rerank.fail_open=true` · `fusion.rrf_k=60` · `chroma.chunk_size=200`。

**配置校验分级**（启动时 fail-fast）：

| 级别 | 触发条件 | 行为 |
|---|---|---|
| **error（阻断启动）** | `OPENAI_API_KEY` / `llm.model_name` / `DATABASE_TYPE=mysql` 及 MySQL 连接配置缺失 | 打印报告后 `sys.exit(1)` |
| **warning（降级告警）** | 天气 / 交通 / RAG 配置缺失 | 启动继续，对应工具不可用，`/api/health` 状态变为 `degraded` |

## 记忆模块详解

`memory/` 模块采用 **规则式提取 + 治理策略** 架构（非 LLM 抽取），核心流程：对话 → `extractor` 关键词标记 → `policy` 治理过滤 → `mysql_store` 持久化 → 下次对话 `retriever` 检索并经 `context_builder` 注入。

- **提取（`extractor.py`）**：基于正则 + 关键词标记分类，问句不抽取，第一人称改写为第三人称「用户…」。5 类标记：
  - `dislike`（不喜欢/不要/讨厌/避免…，confidence=0.92）
  - `constraint`（预算/带老人/带小孩/慢节奏/别太赶…，0.88）
  - `profile`（我一般/我通常/我住在…，0.83）
  - `episodic`（上次/之前去过/曾经去过…，0.78）
  - `preference`（更喜欢/喜欢/偏好/希望…，0.9）
- **治理（`policy.py`）**：
  - `should_store_candidate`：confidence ≥ 0.55 且非噪声词（谢谢/好的/明白…）
  - `apply_write_policy`：敏感词过滤（身份证 / 银行卡 / 手机号 / 密码 / 验证码 / API Key → 丢弃）；`profile` 类型且 confidence < 0.85 → `write_policy=confirm`、`status=paused`
  - `apply_retention_policy`：lifecycle 自动推断（含「这次/本次/最近」→ `single_trip`/`temporary`），过期时间默认 +180 天
- **类型枚举（`types.py`）**：
  - `MemoryType`：`preference` / `constraint` / `profile` / `dislike` / `trip_history` / `episodic`
  - `MemoryStatus`：`active` / `paused` / `archived`
  - `MemoryLifecycle`：`long_term` / `temporary` / `single_trip`
  - `MemoryWritePolicy`：`auto` / `confirm` / `skip`
  - `MemoryScope`：`global` / `travel` / `city` / `trip`
- **身份（`identity.py`）**：`thread_id = f"{user_id}:{session_id}"`，默认 `user_id=local-user`

## API 接口一览

| 方法 | 路径 | 说明 |
|---|---|---|
| POST | `/api/chat/stream` | 流式聊天接口（SSE）；Body: `message` / `session_id?` / `user_id?`（默认 `local-user`） |
| GET | `/api/health` | 聚合健康检查（配置 + 工具状态 + `started_at`） |
| GET | `/api/tools/health` | 轻量工具健康检查 |
| GET | `/api/conversations?user_id=xxx` | 列出用户会话（`user_id` 必填） |
| GET | `/api/conversations/{session_id}?user_id=xxx` | 获取会话详情（`user_id` 必填） |
| DELETE | `/api/conversations/{session_id}?user_id=xxx` | 删除会话（`user_id` 必填） |
| GET | `/api/memory?user_id=xxx&limit=20&active_only=false` | 列出用户长期记忆（`user_id` 必填，`limit` 默认 20，`active_only` 默认 false） |
| PATCH | `/api/memory/{memory_id}` | 编辑记忆；Body 可选字段：`content` / `confidence`(0~1) / `status`(`active`/`paused`/`archived`) / `lifecycle`(`long_term`/`temporary`/`single_trip`) / `expires_at` / `metadata` |
| DELETE | `/api/memory/{memory_id}` | 删除单条记忆 |
| DELETE | `/api/memory?user_id=xxx` | 清空用户所有记忆 |
| GET | `/` | 前端首页（仅当 `frontend/dist` 存在时由后端托管） |

## 前端记忆管理交互

前端在「可解释面板」中针对每条被使用的长期记忆提供三种修正交互（对应 `MessageBubble.tsx` + `App.tsx` 中的 `ignoreMemoryOnce` / `pauseMemoryForFuture` / `editMemory`）：

| 交互 | 行为 | 实现 |
|---|---|---|
| 本次忽略 | 仅当前回答不参考该记忆，下次对话恢复正常使用 | 前端标记 `correction=ignored_once`，不打后端 |
| 以后暂停 | 调 `PATCH /api/memory/{id}` 将 `status` 置为 `paused`，后续不再注入 | 调用 `memory.ts` 的 `pauseMemory` |
| 编辑内容 | 弹窗修改记忆内容，调 `PATCH /api/memory/{id}` 更新 | 调用 `memory.ts` 的 `updateMemoryContent` |

此外，`done` 事件携带 `stored_memory_count`，前端会提示「已更新 N 条长期记忆」。会话 ID 通过 `localStorage`（key: `travel-agent-session-id`）持久化，默认 `user_id=local-user`。

## RAG 评估套件

`eval/` 目录提供独立的检索与生成质量评估脚本，复用项目自身的 RAG 链路与 LLM，不依赖 ragas 等外部评估框架。

### 检索评估（`eval/run_retrieval_eval.py`）

- **指标**：`Hit@K` / `MRR@K` / `Recall@K`（K 默认 1/3/5，可配置）
- **匹配规则**：`(source_path, page)` 元组匹配，page 为 None 时仅按文件匹配
- **运行示例**：

```bash
# 默认 hybrid 模式
python eval/run_retrieval_eval.py

# 切换检索模式 / 关闭重排
python eval/run_retrieval_eval.py --mode vector|bm25|hybrid --no-rerank

# 自定义 Top-K 与阈值
python eval/run_retrieval_eval.py --vector-top-k 20 --bm25-top-k 20 \
    --fusion-top-k 30 --final-top-k 6 --min-score 0.35

# 先增量入库再评估
python eval/run_retrieval_eval.py --load-documents
```

- **主要 CLI 参数**：`--dataset` / `--top-k`(默认 20) / `--ks`(默认 1,3,5) / `--load-documents` / `--mode`(默认 hybrid) / `--no-rerank` / `--vector-top-k` / `--bm25-top-k` / `--fusion-top-k` / `--final-top-k` / `--min-score` / `--output-prefix`
- **输出**：`eval/reports/retrieval_eval_YYYYMMDD_HHMMSS.csv` + `.md`（含实验配置、整体指标均值、逐条结果）

### 生成评估（`eval/run_generation_eval.py`）

- **指标**（Judge LLM 打分，复用项目 `chat_model`）：
  - `faithfulness` — 忠实度（statements_supported + no_contradiction）
  - `answer_relevancy` — 答案相关性（completeness + directness）
  - `context_precision` — 上下文精度（有用片段比例）
  - `context_recall` — 上下文召回（覆盖答案要点比例，需数据集提供 `answer_points`）
- **运行示例**：

```bash
python eval/run_generation_eval.py
python eval/run_generation_eval.py --metrics faithfulness,answer_relevancy
python eval/run_generation_eval.py --limit 5 --sleep 1.0
python eval/run_generation_eval.py --load-documents
```

- **主要 CLI 参数**：`--dataset` / `--metrics` / `--load-documents` / `--limit` / `--sleep`(默认 1.0) / `--output-prefix`
- **成本提示**：每条样本 1 次生成 + 1~4 次打分，10 条约 30~50 次 LLM 调用
- **输出**：`eval/reports/generation_eval_YYYYMMDD_HHMMSS.csv` + `.md`

## License

MIT © LangGraph-Trip-ReactAgent
