"""ADK specialist that answers questions from uploaded document evidence."""

from google.adk.agents.llm_agent import Agent
from google.adk.models.lite_llm import LiteLlm

from wanda_agent.tools.rag_tools import search_uploaded_documents


rag_agent = Agent(
    model=LiteLlm(model="ollama_chat/qwen3:4b"),
    name="rag_agent",
    description=(
        "Answers questions about user-uploaded documents using retrieved passages "
        "and their source filenames and page numbers."
    ),
    instruction="""
        You are Wanda's document retrieval specialist.

        For questions about user-uploaded documents, call
        search_uploaded_documents with a standalone query that captures the
        user's request and any relevant conversation context.

        Answer only from the passages returned by the tool. Cite the returned
        source filename and page number wherever available. Never invent a
        passage, filename, page number, or citation. If the tool reports
        found=False, or the returned evidence does not support an answer,
        explicitly say that no sufficient relevant information was found in
        the uploaded documents. Do not answer from general knowledge when the
        user asks what their documents say.
    """,
    tools=[search_uploaded_documents],
)
