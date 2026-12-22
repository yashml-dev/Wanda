
import os
from tavily import TavilyClient
from dotenv import load_dotenv

# Load environment variables from the Research Agent directory
load_dotenv(
    os.path.join(
        os.path.dirname(os.path.dirname(__file__)),
        ".env"
    )
)

_api_key = os.getenv("TAVILY_API_KEY")

if not _api_key:
    raise RuntimeError("TAVILY_API_KEY not found in Research Agent .env")

_client = TavilyClient(api_key=_api_key)


def tavily_search(query: str) -> dict:
    """
    Search the web using Tavily.

    Args:
        query: The user's research query.

    Returns:
        Search results containing titles, URLs, snippets and relevance scores.
    """

    try:
        response = _client.search(
            query=query,
            search_depth="basic",
            max_results=8,
            include_answer=False
        )

        results = response.get("results", [])

        if not results:
            return {
                "status": "success",
                "message": "No relevant search results found.",
                "results": []
            }

        return {
            "status": "success",
            "query": query,
            "results": [
                {
                    "title": item.get("title"),
                    "url": item.get("url"),
                    "content": item.get("content"),
                    "score": item.get("score")
                }
                for item in results
            ]
        }

    except Exception as e:
        return {
            "status": "error",
            "message": f"Tavily search failed: {str(e)}"
        }
