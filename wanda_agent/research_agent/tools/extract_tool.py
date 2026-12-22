
import os
from urllib.parse import urlparse

from dotenv import load_dotenv
from tavily import TavilyClient


# Load the Research Agent's environment variables
RESEARCH_AGENT_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

load_dotenv(os.path.join(RESEARCH_AGENT_DIR, ".env"))

API_KEY = os.getenv("TAVILY_API_KEY")

if not API_KEY:
    raise RuntimeError("TAVILY_API_KEY not found in Research Agent .env")

client = TavilyClient(api_key=API_KEY)


def tavily_extract(urls: list[str], query: str = "") -> dict:
    """
    Extract actual webpage content from URLs using Tavily.

    Args:
        urls: List of webpage URLs obtained from search results.
        query: Optional research question used to prioritize relevant
               content from the extracted pages.

    Returns:
        Extracted page content and any failed URLs.
    """

    try:
        if not urls:
            return {
                "status": "error",
                "message": "No URLs provided."
            }

        # Limit extraction to five URLs per call
        urls = list(dict.fromkeys(urls))[:5]

        # Validate URL format
        valid_urls = []

        for url in urls:
            parsed = urlparse(url)

            if parsed.scheme in ("http", "https") and parsed.netloc:
                valid_urls.append(url)

        if not valid_urls:
            return {
                "status": "error",
                "message": "No valid HTTP or HTTPS URLs provided."
            }

        # Extract actual webpage content
        response = client.extract(
            urls=valid_urls,
            extract_depth="basic",
            format="markdown",
            timeout=30
        )

        extracted_pages = []

        for item in response.get("results", []):
            extracted_pages.append({
                "url": item.get("url"),
                "raw_content": item.get("raw_content", "")
            })

        failed_pages = response.get("failed_results", [])

        return {
            "status": "success",
            "extracted_count": len(extracted_pages),
            "failed_count": len(failed_pages),
            "results": extracted_pages,
            "failed_results": failed_pages
        }

    except Exception as e:
        return {
            "status": "error",
            "message": f"Tavily extraction failed: {str(e)}"
        }
