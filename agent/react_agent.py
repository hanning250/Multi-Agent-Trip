from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import create_react_agent

from agent.tools.agent_tools import (
    get_current_date,
    get_train_traffic,
    get_weather,
    rag_summarize,
)
from agent.tools.middleware import (
    system_prompt_inject,
    wrap_agent_tools,
)
from model.factory import chat_model


class ReactAgent:
    def __init__(self):
        tools = [
            rag_summarize,
            get_weather,
            get_train_traffic,
            get_current_date,
        ]

        self.checkpointer = MemorySaver()
        self.agent = create_react_agent(
            model=chat_model,
            tools=wrap_agent_tools(tools),
            state_modifier=system_prompt_inject,
            checkpointer=self.checkpointer,
        )

    def execute_stream(self, query: str, thread_id: str, memory_context: str = ""):
        input_dict = {
            "messages": [
                {"role": "user", "content": query},
            ]
        }
        config = {
            "configurable": {
                "thread_id": thread_id,
                "memory_context": memory_context,
            }
        }

        try:
            for chunk in self.agent.stream(
                input_dict,
                config=config,
                stream_mode="values",
            ):
                latest_message = chunk["messages"][-1]
                if isinstance(latest_message, AIMessage) and latest_message.content:
                    yield latest_message.content.strip() + "\n"
        finally:
            pass


if __name__ == "__main__":
    agent = ReactAgent()

    for chunk in agent.execute_stream("北京天气如何", thread_id="local-user:demo-session"):
        print(chunk, end="", flush=True)
