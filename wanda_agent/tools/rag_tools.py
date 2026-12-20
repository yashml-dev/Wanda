
from wanda_agent.rag.retriver import retrieve_documents


def search_uploaded_documents(query: str) -> dict:
    """
    Search the user's uploaded PDF documents.

    Args:
        query: The question to search for in uploaded documents.

    Returns:
        Relevant document passages with source filenames and page numbers.
    """

    results = retrieve_documents(query, top_k=4)

    if not results:
        return {
            "found": False,
            "message": "No relevant information found."
        }

    context = []

    for item in results:
        context.append({
            "content": item["content"],
            "source": item["source"],
            "page": item["page"]
        })

    return {
        "found": True,
        "results": context
    }
