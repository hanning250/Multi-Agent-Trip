"""
ReAct Agent 核心类定义
ReAct 是一种经典的 Agent 工作模式：Reasoning（思考） + Acting（行动）
    1. LLM 根据用户问题，先「思考」应该调用什么工具
    2. 调用工具后拿到返回结果（「行动」）
    3. 再把结果喂给 LLM 继续思考下一步，直到 LLM 觉得可以给出最终答案

本模块的作用：
    - 把 4 个工具（RAG问答、天气查询、火车票查询、获取日期）注册给 Agent
    - 配置 LangGraph 的 MemorySaver 实现「同一线程内的短期记忆」（多轮对话时 LLM 记得前面说过什么）
    - 通过 system_prompt_inject 中间件把系统提示词 + 用户长期记忆注入到每次模型调用前
    - 对外暴露 execute_stream() 方法，以「流式」方式返回 LLM 的输出文字
"""
import uuid

from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import create_react_agent

from agent.tools.agent_tools import (
    get_current_date,
    get_tool_health,
    get_train_traffic,
    get_weather,
    rag_summarize,
)
from agent.tools.middleware import (
    system_prompt_inject,
    wrap_agent_tools,
)
from model.factory import chat_model
from utils.logger_handler import logger


class ReactAgent:
    """
    ReAct Agent 封装类
    使用方式：
        agent = ReactAgent()
        for text in agent.execute_stream("北京天气如何", thread_id="会话ID"):
            print(text, end="")
    """

    def __init__(self):
        """
        初始化 ReAct Agent
        步骤：
            1. 定义可用的工具列表（共 4 个）
            2. 创建 MemorySaver，用于保存 LangGraph 内部对话状态（短期记忆）
            3. 调用 langgraph 提供的 create_react_agent 工厂函数组装出完整的 Agent
        """
        # 注册给 Agent 可用的工具，顺序不影响功能
        #   rag_summarize:   从本地知识库（data/*.txt）中检索资料并总结回答
        #   get_weather:     调用和风天气 API 查询城市未来三天天气预报
        #   get_train_traffic: 调用阿里云 API 查询火车/高铁班次和票价
        #   get_current_date: 获取当前日期字符串（给 LLM 做日期参考，避免它记错今天是几号）
        tools = [
            rag_summarize,
            get_weather,
            get_train_traffic,
            get_current_date,
            get_tool_health,
        ]

        # MemorySaver 是 LangGraph 提供的「运行时检查点」内存存储
        # 作用：同一个 thread_id 的多次请求，会从这里加载之前的消息历史
        # 也就是让 Agent 在同一段对话中记得前面聊过什么（短期记忆，进程重启会丢失）
        self.checkpointer = MemorySaver()
        # 使用 langgraph 预构建的 create_react_agent 创建 ReAct 智能体
        #   model:            推理用的大语言模型（从 factory 中拿到的 ChatOpenAI 实例）
        #   tools:            包了一层中间件的工具列表（中间件会记录日志）
        #   state_modifier:   在把消息喂给 LLM 之前自动调用的函数，用于注入系统提示词 + 长期记忆上下文
        #   checkpointer:     状态持久化，让多轮对话工作
        self.agent = create_react_agent(
            model=chat_model,
            tools=wrap_agent_tools(tools),
            state_modifier=system_prompt_inject,
            checkpointer=self.checkpointer,
        )

    def execute_stream(self, query: str, thread_id: str, memory_context: str = ""):
        """
        流式执行 Agent 并逐段返回 LLM 输出的文字（用于前端打字机效果）

        参数：
            query:           用户本轮输入的问题文本
            thread_id:       对话线程 ID，格式是 "{user_id}:{session_id}"
                             作用是让 MemorySaver 找到对应的历史消息，实现多轮对话
            memory_context:  从 SQLite 长期记忆中检索出的用户偏好上下文文本
                             会通过 configurable 传给 middleware，拼接到系统提示词后面

        产生（yield）：
            每一小段 AI 输出的文字（字符串），通常是一个字、一个词或一句话
            最后统一加一个换行符，让前端显示的段落更清晰
        """
        # 构造 Agent 的初始输入：只有一条用户消息
        # LangGraph 后续会自己把中间的工具调用、工具返回、AI 回复等消息 append 到这个列表里
        input_dict = {
            "messages": [
                {"role": "user", "content": query},
            ]
        }
        # LangGraph 的配置：所有「可配置参数」都放在 configurable 字典里
        #   thread_id:       给 checkpointer 用，定位是哪段对话
        #   memory_context:  自定义字段，在 system_prompt_inject 里会被取出来拼到系统提示词里
        trace_id = uuid.uuid4().hex[:12]
        config = {
            "configurable": {
                "thread_id": thread_id,
                "memory_context": memory_context,
                "trace_id": trace_id,
            }
        }
        logger.info("[Agent请求] 链路ID=%s｜会话ID=%s｜开始处理", trace_id, thread_id)

        try:
            # 以 values 模式流式迭代 Agent 状态
            # stream_mode="values" 的含义是：每当 Agent 内部状态变化一次，就 yield 一次完整的状态值
            # 对于聊天场景，状态里最关键的字段就是 messages（对话消息数组）
            for chunk in self.agent.stream(
                input_dict,
                config=config,
                stream_mode="values",
            ):
                # 每次拿到最新的 messages 数组的最后一条消息
                latest_message = chunk["messages"][-1]
                # 只处理 AIMessage 类型且 content 非空的消息
                # 因为中间还会出现 ToolMessage（工具返回值）、HumanMessage（用户消息）等，这些不需要吐给前端
                if isinstance(latest_message, AIMessage) and latest_message.content:
                    # 去除文字首尾的多余空白，再追加一个换行符
                    # 这样前端每一段收到的内容末尾都有换行，段落之间不会挤成一坨
                    yield latest_message.content.strip() + "\n"
        finally:
            logger.info("[Agent请求] 链路ID=%s｜会话ID=%s｜处理结束", trace_id, thread_id)


if __name__ == "__main__":
    """
    直接运行此文件可以在本地做快速测试：
    不用启动 FastAPI 服务，直接在终端里看到 Agent 流式输出的效果
    """
    agent = ReactAgent()

    # 注意：thread_id 随便写一个即可，只要同一次对话保持一致
    for chunk in agent.execute_stream("北京天气如何", thread_id="local-user:demo-session"):
        print(chunk, end="", flush=True)
