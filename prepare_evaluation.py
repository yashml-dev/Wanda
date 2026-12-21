"""Review hybrid retrieval candidates and write explicit relevance labels."""
import json
import math
import re
from collections import Counter
from pathlib import Path

from wanda_agent.rag.ingestion import collection, embedding_model

ROOT = Path(__file__).resolve().parent
OUTPUT_FILE = ROOT / "wanda_agent" / "data" / "evaluation_dataset.json"
SEMANTIC_TOP_K = 15
BM25_TOP_K = 15
MAX_CANDIDATES = 20
EVALUATION_QUERIES = [
    ("What was Virat Kohli's role in RCB?", True),
    ("What are Virat Kohli's fitness habits?", True),
    ("What are Virat Kohli's major career milestones?", True),
    ("Describe Virat Kohli's batting style.", True),
    ("What does the document say about his leadership?", True),
    ("What does the document say about quantum computing?", False),
]


def tokenize(text):
    return re.findall(r"\b[a-zA-Z0-9]+\b", text.lower())


def bm25_search(query, chunks, top_k=BM25_TOP_K):
    docs = [tokenize(x["content"]) for x in chunks]
    qtokens = tokenize(query)
    if not docs:
        return []
    lengths = [len(x) for x in docs]
    avg_len = sum(lengths) / len(lengths) or 1
    df = Counter(token for doc in docs for token in set(doc))
    scored = []
    for i, tokens in enumerate(docs):
        tf = Counter(tokens)
        score = 0.0
        for term in qtokens:
            f = tf[term]
            if f:
                idf = math.log(1 + (len(docs) - df[term] + .5) / (df[term] + .5))
                score += idf * f * 2.5 / (f + 1.5 * (.25 + .75 * lengths[i] / avg_len))
        if score > 0:
            scored.append((i, score))
    return sorted(scored, key=lambda x: (-x[1], x[0]))[:top_k]


def generate_candidates(query, chunks):
    by_id = {x["chunk_id"]: x for x in chunks}
    n = min(SEMANTIC_TOP_K, collection.count())
    semantic = collection.query(query_embeddings=[embedding_model.encode(query, normalize_embeddings=True).tolist()],
                                n_results=n, include=["documents", "metadatas", "distances"])
    merged = {}
    for rank, (cid, content, metadata, distance) in enumerate(zip(semantic["ids"][0], semantic["documents"][0], semantic["metadatas"][0], semantic["distances"][0]), 1):
        merged[cid] = {"chunk_id": cid, "content": content, "metadata": metadata, "semantic_rank": rank, "bm25_rank": None}
    for rank, (index, _) in enumerate(bm25_search(query, chunks), 1):
        item = by_id[chunks[index]["chunk_id"]]
        merged.setdefault(item["chunk_id"], {**item, "semantic_rank": None, "bm25_rank": None})["bm25_rank"] = rank
    for item in merged.values():
        item["rrf_score"] = sum(1 / (60 + r) for r in (item["semantic_rank"], item["bm25_rank"]) if r is not None)
    return sorted(merged.values(), key=lambda x: (-x["rrf_score"], x["chunk_id"]))[:MAX_CANDIDATES]


def main():
    raw = collection.get(include=["documents", "metadatas"])
    chunks = [{"chunk_id": cid, "content": text, "metadata": meta or {}}
              for cid, text, meta in zip(raw["ids"], raw["documents"], raw["metadatas"]) if text is not None]
    if not chunks:
        raise RuntimeError("ChromaDB collection is empty; cannot prepare labels.")
    dataset = []
    for query, answerable in EVALUATION_QUERIES:
        print(f"\nQUERY: {query}\nExpected answerable: {answerable}")
        relevant = []
        if answerable:
            candidates = generate_candidates(query, chunks)
            if not candidates:
                print("No candidates found; flag this query for review.")
            for i, item in enumerate(candidates, 1):
                meta = item["metadata"]
                print(f"\n[{i}/{len(candidates)}] {item['chunk_id']}\nSource: {meta.get('source', 'Unknown')} | Page: {meta.get('page', 'Unknown')}\n{item['content']}")
                while True:
                    choice = input("Label [r=relevant, n=not relevant, s=skip, q=quit]: ").strip().lower()
                    if choice in {"r", "n", "s", "q"}:
                        break
                    print("Enter r, n, s, or q.")
                if choice == "r":
                    relevant.append(item["chunk_id"])
                if choice == "q":
                    raise SystemExit("Review aborted; output was not written.")
            if not relevant:
                print("REVIEW REQUIRED: no relevant chunk explicitly labelled.")
        dataset.append({"query": query, "answerable": answerable, "relevant_chunk_ids": relevant})
    OUTPUT_FILE.write_text(json.dumps(dataset, indent=4, ensure_ascii=False) + "\n", encoding="utf-8")
    print("\nReview report:")
    for item in dataset:
        candidates = len(item["relevant_chunk_ids"])
        print(f"{item['query']} | relevant={candidates} | review={'yes' if item['answerable'] and not candidates else 'no'}")
    print(f"Saved {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
