
import json
import math
import re

from pathlib import Path
from collections import Counter

from wanda_agent.rag.ingestion import collection, embedding_model


# ---------------------------------------
# CONFIGURATION
# ---------------------------------------

OUTPUT_FILE = (
    Path(__file__).resolve().parent
    / "wanda_agent"
    / "data"
    / "evaluation_dataset.json"
)

SEMANTIC_TOP_K = 15
BM25_TOP_K = 15
MAX_CANDIDATES = 20

EVALUATION_QUERIES = [
    {
        "query": "What was Virat Kohli's role in RCB?",
        "answerable": True
    },
    {
        "query": "What are Virat Kohli's fitness habits?",
        "answerable": True
    },
    {
        "query": "What are Virat Kohli's major career milestones?",
        "answerable": True
    },
    {
        "query": "Describe Virat Kohli's batting style.",
        "answerable": True
    },
    {
        "query": "What does the document say about his leadership?",
        "answerable": True
    },
    {
        "query": "What does the document say about quantum computing?",
        "answerable": False
    }
]


# ---------------------------------------
# TEXT PROCESSING
# ---------------------------------------

def tokenize(text):

    return re.findall(
        r"\b[a-zA-Z0-9]+\b",
        text.lower()
    )


# ---------------------------------------
# BM25 IMPLEMENTATION
# ---------------------------------------

def bm25_search(query, documents, top_k=15):

    tokenized_docs = [
        tokenize(doc) for doc in documents
    ]

    query_tokens = tokenize(query)

    total_docs = len(tokenized_docs)

    if total_docs == 0:
        return []

    doc_lengths = [
        len(tokens) for tokens in tokenized_docs
    ]

    avg_doc_length = (
        sum(doc_lengths) / total_docs
        if total_docs else 0
    )

    document_frequencies = Counter()

    for tokens in tokenized_docs:
        document_frequencies.update(set(tokens))

    k1 = 1.5
    b = 0.75

    scores = []

    for index, tokens in enumerate(tokenized_docs):

        term_frequencies = Counter(tokens)

        score = 0.0

        for term in query_tokens:

            frequency = term_frequencies[term]

            if frequency == 0:
                continue

            df = document_frequencies[term]

            idf = math.log(
                1 + (
                    total_docs - df + 0.5
                ) / (
                    df + 0.5
                )
            )

            denominator = frequency + k1 * (
                1 - b + b * (
                    doc_lengths[index] / avg_doc_length
                    if avg_doc_length else 0
                )
            )

            score += idf * (
                frequency * (k1 + 1)
            ) / denominator

        scores.append((index, score))

    scores.sort(
        key=lambda item: item[1],
        reverse=True
    )

    return [
        (index, score)
        for index, score in scores[:top_k]
        if score > 0
    ]


# ---------------------------------------
# SEMANTIC SEARCH
# ---------------------------------------

def semantic_search(query, top_k=15):

    total_chunks = collection.count()

    if total_chunks == 0:
        return []

    query_embedding = embedding_model.encode(
        query,
        normalize_embeddings=True
    ).tolist()

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k, total_chunks),
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    candidates = []

    if not results["ids"] or not results["ids"][0]:
        return candidates

    for rank, (chunk_id, content, metadata, distance) in enumerate(
        zip(
            results["ids"][0],
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0]
        ),
        start=1
    ):

        candidates.append({
            "chunk_id": chunk_id,
            "content": content,
            "metadata": metadata,
            "semantic_rank": rank,
            "distance": distance
        })

    return candidates


# ---------------------------------------
# HYBRID CANDIDATE GENERATION
# ---------------------------------------

def generate_candidates(query, all_chunks):

    documents = [
        chunk["content"] for chunk in all_chunks
    ]

    semantic_results = semantic_search(
        query,
        SEMANTIC_TOP_K
    )

    bm25_results = bm25_search(
        query,
        documents,
        BM25_TOP_K
    )

    merged = {}

    # Add semantic results
    for item in semantic_results:

        chunk_id = item["chunk_id"]

        merged[chunk_id] = {
            **item,
            "bm25_rank": None
        }

    # Add BM25 results
    for rank, (index, score) in enumerate(
        bm25_results,
        start=1
    ):

        chunk = all_chunks[index]
        chunk_id = chunk["chunk_id"]

        if chunk_id not in merged:

            merged[chunk_id] = {
                "chunk_id": chunk_id,
                "content": chunk["content"],
                "metadata": chunk["metadata"],
                "semantic_rank": None,
                "distance": None,
                "bm25_rank": rank
            }

        else:
            merged[chunk_id]["bm25_rank"] = rank

    # Reciprocal Rank Fusion
    # Combines ranks without comparing incompatible raw scores.
    rrf_k = 60

    for item in merged.values():

        semantic_rank = item["semantic_rank"]
        bm25_rank = item["bm25_rank"]

        score = 0.0

        if semantic_rank is not None:
            score += 1 / (rrf_k + semantic_rank)

        if bm25_rank is not None:
            score += 1 / (rrf_k + bm25_rank)

        item["rrf_score"] = score

    candidates = sorted(
        merged.values(),
        key=lambda item: item["rrf_score"],
        reverse=True
    )

    return candidates[:MAX_CANDIDATES]


# ---------------------------------------
# MANUAL VERIFICATION
# ---------------------------------------

def label_candidates(query, candidates):

    relevant_ids = []

    print("\n" + "=" * 75)
    print("QUESTION:", query)
    print("=" * 75)

    if not candidates:
        print("No candidate chunks discovered.")
        return relevant_ids

    for index, item in enumerate(candidates, start=1):

        metadata = item["metadata"]

        print(f"\nCandidate {index}/{len(candidates)}")
        print("Chunk ID:", item["chunk_id"])
        print("Page:", metadata.get("page", "Unknown"))
        print("Stored source:", metadata.get("source", "Unknown"))
        print("Semantic rank:", item["semantic_rank"])
        print("BM25 rank:", item["bm25_rank"])

        print("\nPassage:")
        print("-" * 60)
        print(item["content"][:1500])
        print("-" * 60)

        while True:

            choice = input(
                "\nRelevant to this question? [y/n/s]: "
            ).strip().lower()

            if choice in ["y", "n", "s"]:
                break

            print("Please enter y, n, or s.")

        if choice == "y":
            relevant_ids.append(item["chunk_id"])

        elif choice == "s":
            print("Skipped. Treating this candidate as unlabelled.")

    return relevant_ids


# ---------------------------------------
# MAIN
# ---------------------------------------

def main():

    print("Loading ChromaDB chunks...")

    data = collection.get(
        include=[
            "documents",
            "metadatas"
        ]
    )

    all_chunks = []

    for chunk_id, content, metadata in zip(
        data["ids"],
        data["documents"],
        data["metadatas"]
    ):

        all_chunks.append({
            "chunk_id": chunk_id,
            "content": content,
            "metadata": metadata
        })

    if not all_chunks:
        print("No chunks found in ChromaDB.")
        return

    print(f"Loaded {len(all_chunks)} chunks.")

    evaluation_dataset = []

    for item in EVALUATION_QUERIES:

        query = item["query"]
        answerable = item["answerable"]

        print("\n\nPreparing:", query)

        candidates = generate_candidates(
            query,
            all_chunks
        )

        if answerable:

            relevant_ids = label_candidates(
                query,
                candidates
            )

            if not relevant_ids:
                print(
                    "\nWARNING: No relevant chunks labelled. "
                    "Verify whether this question is actually answerable."
                )

        else:

            print(
                "\nThis is an unanswerable query. "
                "No relevant chunk IDs should be assigned."
            )

            relevant_ids = []

        evaluation_dataset.append({
            "query": query,
            "answerable": answerable,
            "relevant_chunk_ids": relevant_ids
        })

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        OUTPUT_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            evaluation_dataset,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\n" + "=" * 75)
    print("EVALUATION DATASET CREATED")
    print("Saved to:", OUTPUT_FILE.resolve())
    print("=" * 75)


if __name__ == "__main__":
    main()
