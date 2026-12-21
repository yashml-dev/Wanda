"""Optional duplicate-aware dense, BM25/RRF, and cross-encoder retrieval.

This module is intentionally independent of the ADK agent. It reads Chroma only;
it does not add, update, or delete records.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

import chromadb
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[2]
DB_PATH = ROOT / "wanda_agent" / "data" / "chroma_db"
REGISTRY_FILE = ROOT / "wanda_agent" / "data" / "documents.json"
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
RERANKER_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def open_collection():
    return chromadb.PersistentClient(path=str(DB_PATH)).get_collection("wanda_documents")


def passage_key(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def tokenize(text: str) -> list[str]:
    return re.findall(r"\b\w+\b", text.casefold())


def bm25_rank(query: str, chunks: list[dict[str, Any]], top_n: int) -> list[dict[str, Any]]:
    """Small dependency-free BM25 implementation over the collection snapshot."""
    docs = [tokenize(x["content"]) for x in chunks]
    n_docs = len(docs)
    if not n_docs:
        return []
    lengths = [len(x) for x in docs]
    avg_len = sum(lengths) / n_docs or 1.0
    df = Counter(token for doc in docs for token in set(doc))
    qterms = set(tokenize(query))
    k1, b = 1.5, 0.75
    scored = []
    for i, tokens in enumerate(docs):
        tf = Counter(tokens)
        score = 0.0
        for term in qterms:
            frequency = tf[term]
            if frequency:
                idf = math.log(1 + (n_docs - df[term] + .5) / (df[term] + .5))
                score += idf * frequency * (k1 + 1) / (frequency + k1 * (1 - b + b * lengths[i] / avg_len))
        if score > 0:
            scored.append((score, chunks[i]))
    scored.sort(key=lambda x: (-x[0], x[1]["chunk_id"]))
    return [item for _, item in scored[:top_n]]


def unique_passages(ranked: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result, seen = [], set()
    for item in ranked:
        key = passage_key(item["content"])
        if key in seen:
            continue
        seen.add(key)
        result.append({**item, "passage_hash": key})
    return result


class RetrievalPipeline:
    def __init__(self, dense_pool: int = 60, bm25_pool: int = 60, hybrid_pool: int = 30,
                 rrf_k: int = 60, reranker_name: str = RERANKER_MODEL_NAME):
        self.collection = open_collection()
        self.dense_pool = dense_pool
        self.bm25_pool = bm25_pool
        self.hybrid_pool = hybrid_pool
        self.rrf_k = rrf_k
        self._embedder = None
        self._reranker = None
        self.reranker_name = reranker_name
        self.embedder_init_seconds = None
        self.reranker_init_seconds = None

    @property
    def embedder(self):
        if self._embedder is None:
            start = time.perf_counter()
            try:
                self._embedder = SentenceTransformer(EMBEDDING_MODEL_NAME, device="cpu")
            except Exception as exc:
                raise RuntimeError(f"Could not load dense embedding model {EMBEDDING_MODEL_NAME}: {exc}") from exc
            self.embedder_init_seconds = time.perf_counter() - start
        return self._embedder

    def snapshot(self):
        raw = self.collection.get(include=["documents", "metadatas"])
        return [{"chunk_id": cid, "content": content or "", "metadata": meta or {}}
                for cid, content, meta in zip(raw["ids"], raw["documents"], raw["metadatas"])]

    def dense(self, query: str, top_n: int | None = None):
        count = self.collection.count()
        if not count:
            return []
        top_n = min(top_n or self.dense_pool, count)
        vector = self.embedder.encode(query, normalize_embeddings=True).tolist()
        raw = self.collection.query(query_embeddings=[vector], n_results=top_n,
                                    include=["documents", "metadatas", "distances"])
        out = []
        for rank, (cid, text, meta, dist) in enumerate(zip(raw["ids"][0], raw["documents"][0], raw["metadatas"][0], raw["distances"][0]), 1):
            out.append({"chunk_id": cid, "content": text or "", "metadata": meta or {},
                        "distance": float(dist), "similarity": 1 - float(dist) / 2, "dense_rank": rank})
        return out

    def hybrid(self, query: str):
        dense = self.dense(query, self.dense_pool)
        chunks = self.snapshot()
        sparse = bm25_rank(query, chunks, self.bm25_pool)
        fused = {}
        for name, ranking in (("dense", dense), ("bm25", sparse)):
            for rank, item in enumerate(ranking, 1):
                cid = item["chunk_id"]
                entry = fused.setdefault(cid, {**item, "dense_rank": None, "bm25_rank": None, "rrf_score": 0.0})
                entry[f"{name}_rank"] = rank
                entry["rrf_score"] += 1 / (self.rrf_k + rank)
        ranking = sorted(fused.values(), key=lambda x: (-x["rrf_score"], x["chunk_id"]))
        return unique_passages(ranking)[:self.hybrid_pool]

    def _load_reranker(self):
        if self._reranker is not None:
            return self._reranker
        try:
            from sentence_transformers import CrossEncoder
        except Exception as exc:
            raise RuntimeError("CrossEncoder is unavailable. Install a compatible sentence-transformers version.") from exc
        local_only = os.getenv("WANDA_RERANKER_LOCAL_ONLY", "1").lower() not in {"0", "false", "no"}
        start = time.perf_counter()
        try:
            self._reranker = CrossEncoder(self.reranker_name, device="cpu", local_files_only=local_only)
        except Exception as exc:
            mode = "offline/local-only" if local_only else "online-or-cached"
            raise RuntimeError(f"Could not load CPU cross-encoder {self.reranker_name} ({mode}): {exc}") from exc
        self.reranker_init_seconds = time.perf_counter() - start
        return self._reranker

    def rerank(self, query: str, candidates: list[dict[str, Any]]):
        if not candidates:
            return []
        model = self._load_reranker()
        try:
            scores = model.predict([(query, item["content"]) for item in candidates], show_progress_bar=False)
        except Exception as exc:
            raise RuntimeError(f"Cross-encoder scoring failed: {exc}") from exc
        return [item for _, item in sorted(zip(scores, candidates), key=lambda pair: (-float(pair[0]), pair[1]["chunk_id"]))]

    def retrieve(self, query: str, mode: str = "dense", top_k: int = 10):
        if mode == "dense":
            ranked = unique_passages(self.dense(query, self.dense_pool))
        elif mode == "bm25":
            ranked = unique_passages(bm25_rank(query, self.snapshot(), self.bm25_pool))
        elif mode == "hybrid":
            ranked = self.hybrid(query)
        elif mode == "reranked":
            ranked = self.rerank(query, self.hybrid(query))
        else:
            raise ValueError("mode must be dense, bm25, hybrid, or reranked")
        return ranked[:top_k]

