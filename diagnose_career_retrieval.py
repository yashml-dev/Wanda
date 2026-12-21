"""Read-only retrieval and duplicate-evidence diagnosis for Wanda."""
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import chromadb
import fitz
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent
UPLOADS = ROOT / "wanda_agent" / "data" / "uploads"
DB = ROOT / "wanda_agent" / "data" / "chroma_db"
DATASET = ROOT / "wanda_agent" / "data" / "evaluation_dataset.json"
QUERIES = [
    "What are Virat Kohli's major career milestones?",
    "What was Virat Kohli's role in RCB?",
    "What are Virat Kohli's fitness habits?",
    "Describe Virat Kohli's batting style.",
    "What does the document say about his leadership?",
]
PROFILE_FILES = ["virat_kohli.pdf", "f1ad5065-4a01-4af1-b430-7173f6cb02dc.pdf", "fb338745-18ba-425e-8a8f-0923f1444413.pdf"]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    dataset = json.loads(DATASET.read_text(encoding="utf-8-sig"))
    labels = {item["query"]: set(item["relevant_chunk_ids"]) for item in dataset}
    client = chromadb.PersistentClient(path=str(DB))
    collection = client.get_collection("wanda_documents")
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    report = ["# Wanda Career Milestones Retrieval Diagnosis", "", "Read-only diagnostic. Dataset and ChromaDB were not modified.", ""]

    rankings = {}
    for query in QUERIES:
        emb = model.encode(query, normalize_embeddings=True).tolist()
        raw = collection.query(query_embeddings=[emb], n_results=min(20, collection.count()), include=["documents", "metadatas", "distances"])
        results = []
        for rank, (cid, content, meta, distance) in enumerate(zip(raw["ids"][0], raw["documents"][0], raw["metadatas"][0], raw["distances"][0]), 1):
            similarity = 1 - float(distance) / 2
            item = {"rank": rank, "id": cid, "source": (meta or {}).get("source", "Unknown"), "page": (meta or {}).get("page", "Unknown"), "distance": float(distance), "similarity": similarity, "content": content or "", "relevant": cid in labels[query]}
            results.append(item)
        rankings[query] = results
        report += [f"## Ranking: {query}", "", "|Rank|Chunk ID|Source|Page|Distance|Similarity|Relevant?|", "|---:|---|---|---:|---:|---:|:---:|"]
        for x in results:
            report.append(f"|{x['rank']}|`{x['id']}`|`{x['source']}`|{x['page']}|{x['distance']:.8f}|{x['similarity']:.8f}|{'YES' if x['relevant'] else 'no'}|")
            report += ["", f"**Rank {x['rank']} complete content**", "", "```text", x["content"], "```", ""]
        hits = sum(x["relevant"] for x in results[:10])
        report.append(f"Relevant ground-truth IDs in top 10: {hits}/{len(labels[query])}; unique retrieved evidence groups reported below.")
        report.append("")

    report += ["## Profile PDF and text hash comparison", "", "The three profile PDFs are compared by file hash, extracted page text hashes, and stored chunk hashes.", "", "|File|Bytes|PDF SHA-256|Page text SHA-256 sequence|", "|---|---:|---|---|"]
    pdf_data = {}
    for name in PROFILE_FILES:
        path = UPLOADS / name
        blob = path.read_bytes()
        doc = fitz.open(path)
        pages = [page.get_text("text").strip() for page in doc]
        doc.close()
        pdf_data[name] = pages
        report.append(f"|`{name}`|{len(blob)}|`{sha(blob)}`|`{' '.join(sha(t.encode('utf-8')) for t in pages)}`|")
    exact_pages = all(pdf_data[a] == pdf_data[PROFILE_FILES[0]] for a in PROFILE_FILES[1:])
    report += ["", f"Extracted page text identical across all three PDFs: **{exact_pages}**.", ""]

    all_chunks = collection.get(where={"source": {"$in": PROFILE_FILES}}, include=["documents", "metadatas"])
    by_text = defaultdict(list)
    for cid, content, meta in zip(all_chunks["ids"], all_chunks["documents"], all_chunks["metadatas"]):
        by_text[sha((content or "").encode("utf-8"))].append({"id": cid, "source": (meta or {}).get("source"), "page": (meta or {}).get("page"), "content": content or ""})
    report += ["### Chunk hash equivalence", "", f"Profile chunks: {len(all_chunks['ids'])}; unique chunk text hashes: {len(by_text)}; duplicate copies beyond one per unique text: {len(all_chunks['ids'])-len(by_text)}.", "", "|Chunk text SHA-256|Copies|Sources|Page(s)|", "|---|---:|---|---|"]
    for h, copies in sorted(by_text.items(), key=lambda kv: (kv[1][0]["page"], kv[0])):
        report.append(f"|`{h}`|{len(copies)}|{', '.join('`'+x['source']+'`' for x in copies)}|{', '.join(str(x['page']) for x in copies)}|")

    report += ["", "### Relevant label equivalence by query", ""]
    for query in QUERIES:
        relevant = [x for x in collection.get(ids=list(labels[query]), include=["documents", "metadatas"])["ids"]]
        # Group labeled IDs by exact content hash (the three exact profile copies have the same hash).
        rec = collection.get(ids=relevant, include=["documents", "metadatas"])
        groups = defaultdict(list)
        for cid, text, meta in zip(rec["ids"], rec["documents"], rec["metadatas"]):
            groups[sha((text or "").encode("utf-8"))].append(((meta or {}).get("source"), (meta or {}).get("page"), cid))
        report.append(f"- **{query}**: {len(relevant)} labeled IDs, {len(groups)} unique exact passage(s).")
        for copies in groups.values():
            report.append(f"  - Page {copies[0][1]}, copies: " + ", ".join(f"{s} ({cid})" for s, _, cid in copies))

    report += ["", "### Top-10 unique-passage view", "", "Exact chunk text SHA-256 is the duplicate key.", "", "|Query|ID hits / labeled IDs|Distinct labeled evidence groups|Top-10 distinct passages|Top-10 label groups hit|", "|---|---:|---:|---:|---:|"]
    for query in QUERIES:
        results = rankings[query]
        labeled = collection.get(ids=list(labels[query]), include=["documents"])["documents"] if labels[query] else []
        label_hashes = {sha((text or "").encode("utf-8")) for text in labeled}
        top10_hashes = [sha(x["content"].encode("utf-8")) for x in results[:10]]
        report.append(f"|{query}|{sum(x['relevant'] for x in results[:10])}/{len(labels[query])}|{len(label_hashes)}|{len(set(top10_hashes))}|{len(set(top10_hashes) & label_hashes)}|")
    report += ["", "### Career query top-20 passage groups", ""]
    career_groups = defaultdict(list)
    for item in rankings[QUERIES[0]]:
        career_groups[sha(item["content"].encode("utf-8"))].append(item)
    for copies in sorted(career_groups.values(), key=lambda group: min(x["rank"] for x in group)):
        first = copies[0]
        report.append(f"- Ranks {', '.join(str(x['rank']) for x in copies)}; page {first['page']}; labeled={'yes' if any(x['relevant'] for x in copies) else 'no'}; copies={len(copies)}; passage begins: {first['content'][:180].replace(chr(10), ' ')}")

    report += ["", "## Assessment", "", "Chroma returns all three exact profile copies independently. Exact same-page passage copies therefore consume multiple top-k slots while contributing only one distinct piece of evidence. The career milestone labels are 3 page-3 copies, 3 page-6 copies, and 3 page-10 copies: nine IDs but three unique passages. In this run, only one of the nine labeled IDs is in top 10, and it belongs to one of those three evidence groups. The top 10 contain four distinct passages; three are copies of page 11 legacy text. Thus duplicate copies crowd the ranking, while direct milestone pages are also poorly ranked. Other inspected queries show label duplication too, but their relevant passages rank high enough that every labeled copy appears in top 10.", "", "## Recommendations (priority order)", "", "1. Report exact-passage-group metrics alongside ID-level metrics; this measures evidence coverage without changing labels.", "2. Review the career top-20 passage groups and contents. Treat pages 3, 6, and 10 as three evidence units, not nine independent facts.", "3. Before future ingestion, deduplicate identical PDFs/content or prevent duplicate source copies; handle this separately because it changes collection contents.", "4. After review, re-index a curated corpus and rerun the unchanged evaluation protocol. Avoid tuning retrieval against only these five questions.", ""]
    out = ROOT / "career_milestones_retrieval_diagnosis.md"
    out.write_text("\n".join(report), encoding="utf-8")
    print(f"Wrote {out}")
    print(f"Collection count: {collection.count()}")
    for query in QUERIES:
        top = rankings[query]
        print(f"{query}: top10 label hits={sum(x['relevant'] for x in top[:10])}; distinct exact-content groups in top10={len({sha(x['content'].encode('utf-8')) for x in top[:10]})}")
    print(f"Profile files exactly text-identical: {exact_pages}; unique profile chunk texts: {len(by_text)}")


if __name__ == "__main__":
    main()
