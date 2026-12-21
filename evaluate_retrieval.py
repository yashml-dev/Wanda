"""Validate labels and benchmark dense, BM25/RRF, and optional reranking modes."""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATASET_PATH = ROOT / "wanda_agent" / "data" / "evaluation_dataset.json"
TOP_K_VALUES = (3, 5, 10)
SIMILARITY_THRESHOLD = 0.50


def load_dataset():
    value = json.loads(DATASET_PATH.read_text(encoding="utf-8-sig"))
    if not isinstance(value, list):
        raise ValueError("Dataset root must be a JSON list.")
    return value


def load_advanced_module():
    import importlib.util
    path = ROOT / "wanda_agent" / "rag" / "advanced_retrieval.py"
    name = "_wanda_eval_advanced_retrieval"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def validate_dataset(dataset):
    errors = []
    collection = load_advanced_module().open_collection()
    raw = collection.get(include=["metadatas"])
    live = {cid: meta or {} for cid, meta in zip(raw["ids"], raw["metadatas"])}
    seen = set()
    for i, item in enumerate(dataset, 1):
        label = f"Query #{i}"
        if not isinstance(item, dict):
            errors.append(f"{label}: entry must be an object.")
            continue
        query, answerable, ids = item.get("query"), item.get("answerable"), item.get("relevant_chunk_ids")
        if not isinstance(query, str) or not query.strip():
            errors.append(f"{label}: query must be non-empty.")
        elif query in seen:
            errors.append(f"{label}: duplicate query.")
        else:
            seen.add(query)
        if not isinstance(answerable, bool):
            errors.append(f"{label}: answerable must be boolean.")
        if not isinstance(ids, list) or any(not isinstance(cid, str) for cid in ids):
            errors.append(f"{label}: relevant_chunk_ids must be a list of strings.")
            continue
        if len(ids) != len(set(ids)):
            errors.append(f"{label}: duplicate chunk IDs.")
        if answerable is True and not ids:
            errors.append(f"{label}: answerable query has no labels; review required.")
        if answerable is False and ids:
            errors.append(f"{label}: unanswerable query must have no labels.")
        for cid in ids:
            if cid not in live:
                errors.append(f"{label}: missing Chroma chunk {cid}.")
                continue
            source = live[cid].get("source")
            if not isinstance(source, str) or Path(source).name != source:
                errors.append(f"{label}: invalid stored source metadata for {cid}: {source!r}.")
            elif not (ROOT / "wanda_agent" / "data" / "uploads" / source).is_file():
                errors.append(f"{label}: stored source PDF is missing for {cid}: {source!r}.")
    if errors:
        raise ValueError("Dataset validation failed:\n- " + "\n- ".join(errors))
    return live


def metrics(ranked, id_ranked, id_labels, group_labels, k):
    ids = [x["chunk_id"] for x in id_ranked[:k]]
    groups = [x["passage_hash"] for x in ranked[:k]]
    id_hits = sum(cid in id_labels for cid in ids)
    unique_hits = sum(group in group_labels for group in groups)
    return {
        "p": id_hits / k,
        "r": id_hits / len(id_labels) if id_labels else None,
        "mrr": next((1 / rank for rank, cid in enumerate(ids, 1) if cid in id_labels), 0.0),
        "up": unique_hits / k,
        "ur": unique_hits / len(group_labels) if group_labels else None,
        "umrr": next((1 / rank for rank, group in enumerate(groups, 1) if group in group_labels), 0.0),
        "id_hits": id_hits,
        "unique_hits": unique_hits,
    }


def summarize(dataset, rankings, config):
    print(f"\n## {config}")
    answerable = [x for x in dataset if x["answerable"]]
    all_values = {k: {name: [] for name in ("p", "r", "mrr", "up", "ur", "umrr")} for k in TOP_K_VALUES}
    for item in answerable:
        ids = set(item["relevant_chunk_ids"])
        groups = {rankings["hash_by_id"][cid] for cid in ids}
        ranked = rankings[item["query"]]
        id_ranked = rankings.get(item["query"] + "__ids", ranked)
        print(f"\n{item['query']} | labels {len(ids)} IDs / {len(groups)} unique passages")
        for k in TOP_K_VALUES:
            m = metrics(ranked, id_ranked, ids, groups, k)
            print(f"  @{k}: ID P/R/MRR={m['p']:.3f}/{m['r']:.3f}/{m['mrr']:.3f} hits={m['id_hits']}/{len(ids)} | unique P/R/MRR={m['up']:.3f}/{m['ur']:.3f}/{m['umrr']:.3f} hits={m['unique_hits']}/{len(groups)}")
            for name in all_values[k]:
                all_values[k][name].append(m[name])
    print("\nMacro averages")
    for k, columns in all_values.items():
        vals = {name: sum(v) / len(v) if v else 0 for name, v in columns.items()}
        print(f"  @{k}: ID P/R/MRR={vals['p']:.4f}/{vals['r']:.4f}/{vals['mrr']:.4f} | unique P/R/MRR={vals['up']:.4f}/{vals['ur']:.4f}/{vals['umrr']:.4f}")


def main():
    dataset = load_dataset()
    live = validate_dataset(dataset)
    module = load_advanced_module()
    pipeline = module.RetrievalPipeline()
    print(f"Dataset validation: PASS; collection count={len(live)}; Chroma read-only retrieval only.")
    chunks = pipeline.snapshot()
    hash_by_id = {x["chunk_id"]: module.passage_key(x["content"]) for x in chunks}
    print(f"Exact-content groups: {len(set(hash_by_id.values()))}; duplicate slots: {len(hash_by_id)-len(set(hash_by_id.values()))}.")
    for item in dataset:
        if not item["answerable"]:
            continue
        raw_dense = pipeline.dense(item["query"], pipeline.dense_pool)
        seen_groups = set()
        for target in TOP_K_VALUES:
            consumed = 0
            for result in raw_dense:
                consumed += 1
                seen_groups.add(module.passage_key(result["content"]))
                if len(seen_groups) >= target:
                    break
            print(f"Dedup simulation | {item['query']} | unique@{target}: consumed {consumed} raw slots, {consumed-target} duplicate slots")
            # Recalculate independently for each target.
            seen_groups.clear()
    results_by_mode = {}
    timings = {}
    for mode in ("dense", "bm25", "hybrid"):
        results = {"hash_by_id": hash_by_id}
        elapsed = []
        for item in dataset:
            if item["answerable"]:
                start = time.perf_counter()
                results[item["query"]] = pipeline.retrieve(item["query"], mode=mode, top_k=max(TOP_K_VALUES))
                elapsed.append(time.perf_counter() - start)
                if mode == "dense":
                    # Original dense ranking keeps duplicate IDs for continuity;
                    # unique passage metrics use the deduplicated ranking above.
                    results[item["query"] + "__ids"] = [
                        {**x, "passage_hash": module.passage_key(x["content"])}
                        for x in pipeline.dense(item["query"], pipeline.dense_pool)
                    ]
        results_by_mode[mode] = results
        timings[mode] = elapsed
        summarize(dataset, results, mode)
        print(f"Timing: mean query={sum(elapsed)/len(elapsed):.4f}s; total={sum(elapsed):.4f}s")
    try:
        results = {"hash_by_id": hash_by_id}
        for item in dataset:
            if item["answerable"]:
                results[item["query"]] = pipeline.retrieve(item["query"], mode="reranked", top_k=max(TOP_K_VALUES))
        results_by_mode["reranked"] = results
        summarize(dataset, results, "hybrid + cross-encoder")
        print(f"Cross-encoder initialization seconds: {pipeline.reranker_init_seconds:.3f}")
    except RuntimeError as exc:
        print(f"\nRERANKER BENCHMARK BLOCKED: {exc}")
    print(f"Embedding model initialization seconds: {pipeline.embedder_init_seconds:.3f}")


if __name__ == "__main__":
    main()
