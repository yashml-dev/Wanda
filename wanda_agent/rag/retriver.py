import json
from pathlib import Path

from wanda_agent.rag.ingestion import collection, embedding_model


BASE_DIR = Path(__file__).resolve().parent.parent
REGISTRY_FILE = BASE_DIR / "data" / "documents.json"

DEFAULT_TOP_K = 4
DEFAULT_MIN_SIMILARITY = 0.50


def load_document_registry():
    """Load original filenames from the document registry."""

    if not REGISTRY_FILE.exists():
        return {}

    try:
        with open(REGISTRY_FILE, "r", encoding="utf-8") as file:
            registry = json.load(file)

        return {
            document["stored_filename"]: document["original_filename"]
            for document in registry.get("documents", [])
        }

    except (OSError, json.JSONDecodeError, KeyError, TypeError):
        return {}


def retrieve_documents(
    query: str,
    top_k: int = DEFAULT_TOP_K,
    min_similarity: float = DEFAULT_MIN_SIMILARITY
) -> list:

    if not query or not query.strip():
        return []

    if not -1 <= min_similarity <= 1:
        raise ValueError("min_similarity must be between -1 and 1.")

    total_chunks = collection.count()

    if total_chunks == 0:
        return []

    query_embedding = embedding_model.encode(
        query,
        normalize_embeddings=True
    ).tolist()

    candidate_k = min(top_k * 3, total_chunks)

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=candidate_k,
        include=["documents", "metadatas", "distances"]
    )

    documents = results.get("documents")
    metadatas = results.get("metadatas")
    distances = results.get("distances")

    if not documents or not documents[0]:
        return []

    filename_mapping = load_document_registry()

    retrieved = []

    for chunk_id, document, metadata, distance in zip(
        results["ids"][0],
        documents[0],
        metadatas[0],
        distances[0]
    ):

        if document is None or metadata is None or distance is None:
            continue

        # ChromaDB default metric: squared L2 distance.
        similarity = 1 - (float(distance) / 2)

        if similarity < min_similarity:
            continue

        stored_filename = metadata.get("source", "Unknown document")

        original_filename = filename_mapping.get(
            stored_filename,
            stored_filename
        )

        retrieved.append({
            "chunk_id": chunk_id,
            "content": document,
            "source": original_filename,
            "stored_filename": stored_filename,
            "page": metadata.get("page"),
            "similarity": round(similarity, 4),
            "distance": float(distance)
        })

    retrieved.sort(
        key=lambda item: item["similarity"],
        reverse=True
    )

    return retrieved[:top_k]