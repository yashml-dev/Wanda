# Duplicate-Aware Retrieval Evaluation and Optimization

## Scope and safeguards

Benchmarked the unchanged `wanda_agent/data/evaluation_dataset.json` and live `wanda_documents` collection. No labels, uploads, or Chroma records were changed. Exact duplicate groups use SHA-256 over the exact UTF-8 chunk text; no semantic merging is performed. Retrieval runs are read-only.

## Duplicate groups and ground truth

The collection contains 71 chunks: 66 profile chunks and 5 resume chunks. Exact text hashing yields 27 groups and 44 redundant slots. The three profile PDFs are byte-identical; every one of the profile's 22 chunk texts has three copies.

|Query|Relevant IDs|Unique relevant passages|Redundant relevant copies|
|---|---:|---:|---:|
|RCB role|3|1|2|
|Fitness habits|3|1|2|
|Career milestones|9|3|6|
|Batting style|3|1|2|
|Leadership|6|2|4|

Career evidence groups are the page 3 Under-19 milestone passage, page 6 career milestone passage, and page 10 records/awards passage. The nine labels are three exact copies of each passage.

## Metrics

Unique results are exact-text deduplicated in ranking order, keeping the highest-ranked copy. Unique Precision@K is unique relevant groups in the first K unique results divided by K. Unique Recall@K divides those hits by the number of unique relevant groups. Unique MRR uses the first matching unique result's rank. ID metrics count chunk IDs against existing labels; dense ID metrics use the raw dense ranking, while unique metrics use its deduplicated simulation. BM25 and hybrid return deduplicated candidates, so their ID metrics count the selected representative IDs against existing labels. Macro values average the five answerable queries. The unanswerable query is not included in relevance metrics.

## Benchmark results

All numbers are macro averages. Each cell is P/R/MRR. Primary metrics are unique-passage values.

|Mode|Unique @3|Unique @5|Unique @10|ID @3|ID @5|ID @10|
|---|---|---|---|---|---|---|
|Dense baseline + duplicate filtering|0.3333 / 0.8000 / 0.8000|0.2800 / 0.9333 / 0.8500|0.1400 / 0.9333 / 0.8500|0.8000 / 0.7000 / 0.8000|0.5600 / 0.7667 / 0.8000|0.3200 / 0.8222 / 0.8200|
|BM25 only + duplicate filtering|0.2000 / 0.4667 / 0.6000|0.2000 / 0.6333 / 0.6500|0.1600 / 1.0000 / 0.6750|0.2000 / 0.1556 / 0.6000|0.2000 / 0.2111 / 0.6500|0.1600 / 0.3333 / 0.6750|
|Dense + BM25 + RRF + duplicate filtering|0.3333 / 0.8000 / 0.5667|0.2800 / 0.9333 / 0.6167|0.1600 / 1.0000 / 0.6167|0.3333 / 0.2667 / 0.5667|0.2800 / 0.3111 / 0.6167|0.1600 / 0.3333 / 0.6167|
|Hybrid + cross-encoder|Not measured: model weights not cached and network access unavailable.| | | | | |

### Priority query metrics (unique P/R/MRR)

|Query|Mode|@3|@5|@10|
|---|---|---|---|---|
|Career milestones|Dense|0.000 / 0.000 / 0.000|0.400 / 0.667 / 0.250|0.200 / 0.667 / 0.250|
|Career milestones|BM25|0.333 / 0.333 / 1.000|0.400 / 0.667 / 1.000|0.300 / 1.000 / 1.000|
|Career milestones|Hybrid RRF|0.000 / 0.000 / 0.000|0.400 / 0.667 / 0.250|0.300 / 1.000 / 0.250|
|Fitness|Dense|0.333 / 1.000 / 1.000|0.200 / 1.000 / 1.000|0.100 / 1.000 / 1.000|
|Fitness|BM25|0.333 / 1.000 / 1.000|0.200 / 1.000 / 1.000|0.100 / 1.000 / 1.000|
|Fitness|Hybrid RRF|0.333 / 1.000 / 1.000|0.200 / 1.000 / 1.000|0.100 / 1.000 / 1.000|
|Leadership|Dense|0.667 / 1.000 / 1.000|0.400 / 1.000 / 1.000|0.200 / 1.000 / 1.000|
|Leadership|BM25|0.000 / 0.000 / 0.000|0.200 / 0.500 / 0.250|0.200 / 1.000 / 0.250|
|Leadership|Hybrid RRF|0.667 / 1.000 / 0.500|0.400 / 1.000 / 0.500|0.200 / 1.000 / 0.500|

## Duplicate removal simulation

The dense baseline is deduplicated in ranked order without modifying Chroma. For career milestones, unique-passage recall is 0/3 at K=3, 2/3 at K=5, and 2/3 at K=10. The original ID-level top-10 result was 1/9. Exact-copy filtering alone improves the interpretation and yields two unique evidence groups by top 5/10, but leaves the third relevant group outside the top 10. Duplicate filtering therefore does not solve the career ranking weakness.

Top-20 raw dense ranking groups, in order: page 11 passage A (ranks 1–3, irrelevant), page 11 passage B (4–6, irrelevant), page 1 contents page (7–9, irrelevant), page 10 records passage (10–12, relevant), page 3 Under-19 passage (13–15, relevant), page 2 passage A (16–18, irrelevant), page 2 passage B (19–20, irrelevant). Thus the first ten raw slots include six repeat copies after the first occurrence of each passage group. The duplicate-aware simulation retains ranks 1, 4, 7, 10, 13, then continues scanning until it has the requested number of unique passages.

## Conditional optimization decision

The optimization condition is met. Dense-only unique recall for career milestones is zero at K=3 and only 0.667 at K=5 and K=10, with MRR@10 0.25. BM25 retrieves all three unique milestone passages by K=10 (recall 1.0, MRR 1.0). Hybrid RRF also reaches recall 1.0 at K=10, but does not improve career MRR versus dense and is worse at K=3. Hybrid fully restores recall at 10, but is not consistently superior: its macro unique recall is 1.0 at 10 versus dense 0.9333; its macro unique MRR is lower (0.6167 versus 0.8500). On leadership, hybrid has MRR@10 0.50 versus dense 1.0. This small six-query dataset does not establish a generally better default.

The optional hybrid pipeline is implemented for experimentation; dense-only remains the fallback. Cross-encoder reranking is implemented as a modular optional stage, but its benchmark is blocked because `cross-encoder/ms-marco-MiniLM-L-6-v2` is not cached and this environment cannot access Hugging Face. No reranker performance claim is made.

## Runtime and resource observations

Measured on the existing Windows `.venv`, CPU, with cached dense model weights in offline mode:

- Dense model initialization: 0.365 seconds in the completed benchmark process (a separate cold-load measurement was 0.513 seconds).
- Mean query time: dense 0.1089 s, BM25 0.0077 s, hybrid 0.0241 s (five answerable queries; timing is process-local and should be treated as indicative).
- Dense model RSS increase in a separate cold-load process: approximately 112.2 MiB (426.5 MiB before, 538.8 MiB after model load). Cross-encoder initialization, query time, and memory: not measurable because model loading failed before initialization.
- The evaluator explicitly requests CPU for the embedding model and cross-encoder. Cached `all-MiniLM-L6-v2` loaded successfully offline. CPU compatibility of the uncached cross-encoder is expected through Sentence Transformers but was not verified by execution.

## Implementation and limitations

`wanda_agent/rag/advanced_retrieval.py` provides dense retrieval, dependency-free BM25, RRF, exact duplicate filtering, and optional CPU cross-encoder reranking over at most 30 fused candidates. Modes are `dense`, `bm25`, `hybrid`, and `reranked`. Parameters and model names are configurable through the pipeline constructor. `WANDA_RERANKER_LOCAL_ONLY=1` is the default; setting it to `0` allows Hugging Face lookup where network access is permitted. The existing `retriver.py`, agent orchestration, chunking, embeddings, and Chroma data are unchanged.

The dataset has only five answerable queries and duplicated exact documents. The labels for career milestones cover three broad passages, so this evaluation cannot show how robust retrieval is across varied question wording or corpora. Relevance remains ID-based in the source dataset; grouping occurs only for evaluation.
