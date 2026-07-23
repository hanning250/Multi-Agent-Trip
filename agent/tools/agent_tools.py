import datetime
from langchain_core.tools import tool
from rag.rag_service import RagSummarizeService
from agent.tools.Traffic_Tool import get_train_traffic
from agent.tools.Weather_Tool import get_weather


rag = RagSummarizeService()


@tool
def rag_summarize(query: str) -> str:
    """Retrieve supporting material from the vector store."""
    return rag.rag_summarize(query)


@tool
def get_current_date() -> str:
    """Return the current date in YYYY-MM-DD format."""
    return datetime.date.today().strftime("%Y-%m-%d")
