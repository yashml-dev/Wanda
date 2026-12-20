import json
from pathlib import Path

from wanda_agent.rag.ingestion import collection


OUTPUT_FILE = Path("chunks_catalog.json")


def export_chunks():

    data = collection.get(
        include=["documents", "metadatas"]
    )

    chunks = []

    for chunk_id, document, metadata in zip(
        data["ids"],
        data["documents"],
        data["metadatas"]
    ):
        chunks.append({
            "chunk_id": chunk_id,
            "content": document,
            "source": metadata.get("source"),
            "page": metadata.get("page")
        })

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        json.dump(chunks, file, indent=4, ensure_ascii=False)

    print(f"Exported {len(chunks)} chunks.")
    print(f"Saved to: {OUTPUT_FILE.resolve()}")


if __name__ == "__main__":
    export_chunks()