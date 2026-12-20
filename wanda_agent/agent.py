from google.adk.agents.llm_agent import Agent
from google.adk.models import FallbackModel
from google.adk.models.google_llm import Gemini
from google.adk.agents import Agent
from google.genai import types

from wanda_agent.tools.rag_tools import (
    search_uploaded_documents
)

retry_config = types.HttpRetryOptions(
    attempts=3,
    initial_delay=1.0,
    max_delay=8.0,
    exp_base=2,
    jitter=1.0
)

model_with_fallback = FallbackModel(
    models=[
        Gemini(
            model="gemini-3.5-flash-lite",
            retry_options=retry_config
        ),
        Gemini(
            model="gemini-3.5-flash-lite",
            retry_options=retry_config
        )
    ]
)

root_agent = Agent(
    model='gemini-3.5-flash-lite',
    name='wanda',
    description='Wanda is an intelligent AI assistant with document retrieval capabilities.',
    instruction="""
    You are Wanda, an intelligent AI assistant.

    You have access to a document retrieval tool.

    Rules:
    1. Answer general questions using your knowledge.
    2. When a user asks about uploaded documents,
       use search_uploaded_documents.
    3. Base document-specific answers on retrieved context.
    4. Mention the source filename and page number.
    5. If retrieval finds no relevant information,
       clearly tell the user.
    6. Never fabricate document contents or citations.
    7. Explain retrieved information in natural language.
    """,
    tools = [
        search_uploaded_documents
    ]
)
