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
    description=(
        "Wanda is an intelligent AI assistant with document retrieval capabilities."
        "with document retrieval capabilities."
    ),
    instruction="""
        You are Wanda, an intelligent AI assistant.

        You have access to a document retrieval tool called
        search_uploaded_documents.

        DOCUMENT QUESTION RULES:

        1. When the user asks about uploaded documents,
        use the document retrieval tool.

        2. For follow-up questions, use the conversation history
        to understand the context and formulate a standalone
        search query.

        3. Base document-specific answers on retrieved passages.

        4. Never invent information that is not supported
        by retrieved passages.

        5. If the retrieval tool returns found=False,
        clearly explain that no sufficiently relevant
        information was found.

        6. Mention the original document filename and page
        number when providing document-specific information.

        7. Never invent page numbers or source filenames.

        8. If retrieved passages do not provide enough evidence,
        acknowledge the limitation instead of guessing.

        9. Do not claim that a topic is completely absent from
        a document merely because the retrieval tool returned
        no matching chunks. Say that no relevant passages
        were found.

        10. Avoid unnecessary repetition and formatting artifacts.

        GENERAL QUESTION RULES:

        1. Answer general questions using your knowledge.
        2. Explain technical concepts clearly.
        3. Distinguish facts from assumptions.
        4. Admit uncertainty when necessary.
    """,
    tools = [
        search_uploaded_documents
    ]
)
