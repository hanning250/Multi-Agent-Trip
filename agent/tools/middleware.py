"""
Agent 中间件模块。

什么是"中间件"？
中间件就像一个"拦截器"或"过滤器"，可以在某个流程的执行前后，
自动插入一些通用逻辑（比如打日志、注入参数、做监控、限速等）。
好处是不用每个业务函数都重复写这些通用代码，维护起来更集中。

本模块提供两个中间件能力：

1. system_prompt_inject
   作用位置：LangChain/LangGraph 调用大模型（LLM）之前。
   做什么：
   - 在真正的对话消息最前面，插入一条"系统提示词（SystemMessage）"。
   - 系统提示词由两部分组成：
       a) 从配置文件加载的系统角色设定（load_system_prompts 读取）。
       b) 如果 config 里带了 memory_context（长期记忆），也拼接到系统提示中。
   - 顺带打日志：记录调用前有多少条消息，以及最后一条消息的内容（调试用）。

2. wrap_agent_tools（以及内部使用的 wrap_agent_tool）
   作用位置：每次 Agent 调用工具之前/之后。
   做什么：
   - 给每个工具包一层"监视器"：调用前打印工具名和参数，调用后打印成功日志。
   - 如果调用失败，打印错误日志并重新抛出异常（不吞掉错误，让上层还能处理）。
   - 同时支持同步（invoke）和异步（ainvoke）两种调用方式。

使用方式：
    - system_prompt_inject：作为 LangGraph 中"调用模型"节点前的预处理函数。
    - wrap_agent_tools：把 Agent 要用的工具列表全部传进去，返回包装后的新列表，再交给 Agent。
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from langchain_core.messages import BaseMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from langchain_core.tools.structured import StructuredTool

from utils.logger_handler import logger
from utils.prompt_loader import load_system_prompts


def system_prompt_inject(state: dict[str, Any], config: RunnableConfig | None = None) -> Sequence[BaseMessage]:
    """
    模型调用前的中间件：注入系统提示词 + 记忆上下文，并打印调用前日志。

    == LangGraph/LangChain 的消息模型简单说明 ==
    与大模型的一次对话通常是一个消息列表，消息有三种核心类型：
        - SystemMessage  : 系统提示词，放在最前面，告诉大模型"你是谁、该做什么"。
        - HumanMessage   : 用户说的话。
        - AIMessage      : AI/大模型的回复。
    这个函数的作用就是把 SystemMessage 插入到现有消息列表的最前面，然后返回。

    == memory_context 是什么？==
    多轮对话中，Agent 可能需要记住一些"跨对话的长期偏好"（比如"用户是素食主义者"）。
    这些信息不需要每次都放到消息列表里，而是通过 config 的 configurable.memory_context 传入，
    在这里统一拼接到系统提示词中，效果更好、更省 token。

    参数:
        state:  LangGraph 传进来的状态 dict，本函数只用其中的 "messages" 字段（消息列表）。
        config: LangChain 的 RunnableConfig 对象，可选。
                我们从 config["configurable"]["memory_context"] 里拿长期记忆上下文。

    返回:
        Sequence[BaseMessage]: 新的消息列表，结构是 [SystemMessage, ...原消息们]。
                               这个返回值会被直接传给大模型作为输入。
    """
    messages = state["messages"]
    # INFO 级别日志：记录马上要调用模型了，目前有多少条消息（快速观察对话长度）
    logger.info(f"[log_before_model]即将调用模型，带有{len(messages)}条消息。")

    if messages:
        # DEBUG 级别日志：打印最后一条消息的类型和内容
        # 这样调试时能快速看到"用户刚刚问了什么"或"模型上一轮说了什么"
        latest_message = messages[-1]
        # getattr 加兜底：确保不管是什么子类的消息，都能拿到内容字符串
        content = getattr(latest_message, "content", str(latest_message))
        logger.debug(f"[log_before_model]{type(latest_message).__name__} | {str(content).strip()}")

    # 从 config 中解 configurable 字典（LangChain 的约定：用户自定义参数都放这里）
    configurable = (config or {}).get("configurable", {})
    memory_context = configurable.get("memory_context", "")

    # 系统提示词的两部分：基础角色设定 + 长期记忆上下文
    prompt_parts = [load_system_prompts()]
    # 记忆上下文非空时才追加，避免系统提示里多一个空行
    if memory_context:
        prompt_parts.append(memory_context)

    # 返回新的消息列表：
    #   第 0 条是我们构造的 SystemMessage（两部分之间用两个换行分隔，视觉更清晰）
    #   之后跟着原有的全部消息（*messages 是列表解包语法）
    return [SystemMessage(content="\n\n".join(prompt_parts)), *messages]


def wrap_agent_tool(tool: BaseTool) -> BaseTool:
    """
    给单个工具包一层"日志监控中间件"。

    核心思路（装饰器模式）：
        不修改原工具的任何业务逻辑，而是在外层套一个新函数。
        新函数在调用原工具前后插入"打日志"的代码，再把原工具的结果原样返回。
        最后用 StructuredTool.from_function 把包好的新函数重新注册成工具，
        保持名称、描述、参数 schema 都和原工具一致，Agent 用起来完全没区别。

    为什么同时写 wrapped_func 和 wrapped_coroutine？
        LangChain 的工具支持两种调用方式：
        - tool.invoke(...)   : 同步调用（普通函数）。
        - await tool.ainvoke(...): 异步调用（async 协程函数）。
        为了两种方式都能记录日志，我们把同步版和异步版都包了一层。

    参数:
        tool: 原始的 BaseTool 对象（例如被 @tool 装饰过的 rag_summarize、get_weather 等）。

    返回:
        BaseTool: 一个全新的 StructuredTool 对象，行为与原工具一致，但多了日志打印。
    """

    def wrapped_func(config: RunnableConfig | None = None, **kwargs: Any) -> Any:
        """
        同步版包装函数：在原工具的 invoke() 前后打日志。

        参数:
            config: LangChain 运行时配置对象，原样透传给原工具。
            **kwargs: 调用工具的业务参数（比如 city="北京"），原样透传。

        返回:
            Any: 原工具的返回结果，完全不修改。

        异常:
            Exception: 原工具抛什么异常，这里就重新抛什么异常（不吞错）。
        """
        # 调用前：打 INFO 日志记录工具名和入参，便于排查"Agent 到底让工具做了什么"
        logger.info(f"[tool monitor]执行工具：{tool.name}")
        logger.info(f"[tool monitor]传入参数：{kwargs}")

        try:
            # 调用原工具：invoke + 传参 + 透传 config
            result = tool.invoke(kwargs, config=config)
            # 调用成功：打 INFO 日志，便于确认哪些工具调用成功了
            logger.info(f"[tool monitor]工具{tool.name}调用成功")
            return result
        except Exception as exc:
            # 调用失败：打 ERROR 日志记录原因，然后原样抛出
            # 日志里一定要带 tool.name，因为多个工具同时使用时需要定位是哪个坏了
            logger.error(f"工具{tool.name}调用失败，原因：{str(exc)}")
            raise

    async def wrapped_coroutine(config: RunnableConfig | None = None, **kwargs: Any) -> Any:
        """
        异步版包装函数：在原工具的 ainvoke() 前后打日志。

        逻辑与同步版完全一致，区别只在于使用了 await + ainvoke 来支持异步调用。
        详细注释请参考上面的 wrapped_func。

        参数:
            config: 同同步版。
            **kwargs: 同同步版。

        返回:
            Any: 原工具的异步返回结果。

        异常:
            Exception: 原工具抛什么，这里重新抛什么。
        """
        logger.info(f"[tool monitor]执行工具：{tool.name}")
        logger.info(f"[tool monitor]传入参数：{kwargs}")

        try:
            # 异步调用要用 await，否则拿到的只是一个协程对象，不会真正执行
            result = await tool.ainvoke(kwargs, config=config)
            logger.info(f"[tool monitor]工具{tool.name}调用成功")
            return result
        except Exception as exc:
            logger.error(f"工具{tool.name}调用失败，原因：{str(exc)}")
            raise

    # 用 StructuredTool.from_function 把两个包装函数重新注册成 StructuredTool
    # 这里保留原工具的所有元信息（name、description、args_schema 等），
    # 这样 Agent 看到的工具描述和参数 schema 和原来一模一样，完全无感知
    return StructuredTool.from_function(
        func=wrapped_func,
        coroutine=wrapped_coroutine,
        name=tool.name,
        description=tool.description,
        args_schema=tool.args_schema,
        return_direct=tool.return_direct,
        response_format=tool.response_format,
    )


def wrap_agent_tools(tools: Sequence[BaseTool]) -> list[BaseTool]:
    """
    批量包装工具：对一个工具列表中的每个工具，都调用 wrap_agent_tool 包一层。

    为什么需要这个批量函数？
        Agent 在初始化时通常传入的是一个工具列表（如 [rag_summarize, get_weather, get_train_traffic]）。
        用这个函数可以一行代码把列表里的所有工具都包上中间件，不用一个个手动调用 wrap_agent_tool。

    参数:
        tools: 原始工具序列（list / tuple 都可以）。

    返回:
        list[BaseTool]: 包装后的新工具列表（顺序与原列表一致）。
    """
    # 列表推导式：逐个包装，生成新列表返回
    return [wrap_agent_tool(tool) for tool in tools]
