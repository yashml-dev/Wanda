
from wanda_agent.rag.retriver import retrieve_documents


def search_uploaded_documents(query: str) -> dict:
    """
    Search uploaded PDF documents for relevant passages.
    """

    results = retrieve_documents(query, top_k=4, min_similarity=0.5)

    if not results:
        return {
            "found": False,
            "message": ("No sufficient relevant passages were found"
                        "in the uploaded documents."),
            "results": []
        }

    context = []

    for item in results:
        context.append({
            "content": item["content"],
            "source": item["source"],
            "page": item["page"],
            "similarity" : item["similarity"]
        })

    return {
        "found": True,
        "total_results": len(context),
        "results": context
    }
