# Wanda Project Cleanup Audit

**Scope:** Read-only inspection of the project tree, imports, configuration presence, and in-project references. No existing project file, dataset, registry, PDF, or Chroma file was changed. This report is the only file created for this task. Secret values were not read or included.

## Project structure overview

```text
Wanda/
├── api.py                         FastAPI application
├── wanda_agent/
│   ├── agent.py                   Google ADK root agent
│   ├── tools/rag_tools.py         ADK RAG tool
│   ├── rag/
│   │   ├── ingestion.py           PDF ingestion, embeddings, Chroma setup
│   │   ├── retriver.py            Existing dense retrieval used by the ADK tool
│   │   └── advanced_retrieval.py  Optional dense/BM25/RRF/dedup/reranker pipeline
│   ├── data/
│   │   ├── documents.json         Upload registry
│   │   ├── evaluation_dataset.json
│   │   ├── evaluation_dataset.json.bak
│   │   ├── uploads/               Four uploaded PDFs
│   │   └── chroma_db/             Persistent Chroma files
│   ├── .env                       Secret-bearing local configuration (present)
│   ├── .gitignore
│   └── .adk/session.db            Local ADK session state
├── evaluate_retrieval.py          Evaluation and benchmark CLI
├── prepare_evaluation.py          Interactive relevance-labeling CLI
├── diagnose_career_retrieval.py   Detailed retrieval diagnostic generator
├── career_milestones_retrieval_diagnosis.md
├── duplicate_aware_retrieval_evaluation.md
├── export_chunks.py               Chroma snapshot export utility
├── chunks_catalog.json            Previously exported chunk snapshot
├── test_gemini.py                 Manual Gemini API smoke test
├── prepare_evalution.py           Empty misspelled legacy path
├── .venv/                         Local Python 3.14 environment
├── __pycache__/                   Python bytecode cache
└── wanda_agent/**/__pycache__/    Python bytecode caches
```

There is no checked-in `requirements.txt`, `pyproject.toml`, lock file, setup configuration, pytest configuration, or root `.gitignore`. The Windows `.venv` currently holds the executable environment and installed packages, but it is not a dependency specification.

## KEEP

| Relative path | Purpose | Reason and dependencies/references |
|---|---|---|
| `api.py` | FastAPI document upload/list/delete endpoints | Application entry point. Imports `wanda_agent.rag.ingestion`; upload/delete depend on files, registry, and Chroma. |
| `wanda_agent/__init__.py` | Package initialization | Imports `agent.py`; needed by existing `wanda_agent` package imports, although it makes unrelated imports initialize ADK. |
| `wanda_agent/agent.py` | ADK agent and Gemini configuration | Current assistant orchestration; imports `tools/rag_tools.py` and Google ADK/GenAI. |
| `wanda_agent/tools/rag_tools.py` | ADK tool wrapper | Called by `agent.py`; imports `rag/retriver.py`. |
| `wanda_agent/rag/ingestion.py` | PDF parsing, chunking, embedding, Chroma collection setup and deletes | Runtime dependency of API and existing dense retrieval. Uses PyMuPDF, ChromaDB, Sentence Transformers, and LangChain text splitters. |
| `wanda_agent/rag/retriver.py` | Existing dense retrieval path | Imported by the ADK tool and the document registry mapping is used for display. Despite the spelling, it is an active module path. |
| `wanda_agent/rag/advanced_retrieval.py` | Optional dense, BM25, RRF, exact deduplication and cross-encoder pipeline | Current optional functionality. Imported directly by `evaluate_retrieval.py`; do not remove because the cross-encoder was not benchmarked yet. |
| `wanda_agent/data/documents.json` | Upload registry | Read/written by FastAPI and read by dense retrieval for original filename display. |
| `wanda_agent/data/uploads/*.pdf` (4 files) | Uploaded source documents | Required for document provenance and current RAG corpus; filenames are referenced by Chroma metadata. Do not remove based on current registry mismatch. |
| `wanda_agent/data/chroma_db/chroma.sqlite3` | Chroma metadata and records | Persistent vector database state. Required at runtime. |
| `wanda_agent/data/chroma_db/f9354cdc-644b-4b84-a62c-6a8aaf958352/{data_level0.bin,header.bin,length.bin,link_lists.bin}` | Chroma HNSW index data | Required parts of the persisted vector index. Treat as one database unit with `chroma.sqlite3`. |
| `wanda_agent/data/evaluation_dataset.json` | Ground-truth evaluation data | Required by `evaluate_retrieval.py` and `diagnose_career_retrieval.py`; labels are curated state. |
| `evaluate_retrieval.py` | Validation and benchmark CLI | Evaluation entry point; directly loads `advanced_retrieval.py`. |
| `prepare_evaluation.py` | Explicit interactive labeling tool | Uses Chroma/embedding search and writes the evaluation dataset. Useful for future reviewed label updates. |
| `wanda_agent/.env` | Local API credentials/configuration | Referenced by `test_gemini.py`; secret values must remain private. Preserve. |
| `wanda_agent/.gitignore` | Ignore rules | Contains `.env` and `.adk/` ignore entries. Preserve. |
| `.git/` | Git repository metadata | Needed for version control and change history. Not application data. |
| `.venv/` | Current Windows Python environment | Used for all verified local commands and contains ADK, Chroma, model, and API packages. It is machine-specific and rebuildability is currently uncertain because no dependency manifest exists. |

## ARCHIVE

| Relative path | Purpose | Reason and dependencies/references |
|---|---|---|
| `duplicate_aware_retrieval_evaluation.md` | Phase 2 evaluation and optimization report | Useful benchmark/history report, including limitations and reranker blocker. Keep as documentation; not imported. |
| `career_milestones_retrieval_diagnosis.md` | Full top-20 retrieval and duplicate diagnosis | Evidence record with complete chunk content/rankings. Large (about 102 KB), but explicitly useful historical evidence. Not runtime-imported. |
| `diagnose_career_retrieval.py` | Reproduces detailed diagnostic and writes the career report | Useful investigation utility. It imports Chroma and the embedding model; output target is `career_milestones_retrieval_diagnosis.md`. It is separate from routine evaluation. |
| `chunks_catalog.json` | Exported snapshot of Chroma chunk content/metadata | Useful offline inspection artifact, but can become stale. Generated by `export_chunks.py`; contains three duplicate profile copies and resume chunks. Not a live source of truth. |
| `export_chunks.py` | Exports collection chunks to the catalog | Useful maintenance/debug utility; imports ingestion and writes `chunks_catalog.json`. Running it overwrites the snapshot, so preserve the current file unless deliberately regenerating it. |
| `test_gemini.py` | Manual Gemini API smoke test | Not a unit test suite; reads `.env` and makes external model calls that may incur quota/cost. Archive if no longer used, but retain if model connectivity checks remain useful. |
| `wanda_agent/data/evaluation_dataset.json.bak` | Backup of the pre-correction relevance dataset | Historical safety copy; do not treat as a second active evaluation dataset. Keep archived for provenance. |

## REMOVE CANDIDATE

| Relative path | Purpose | Reason | Risk if removed |
|---|---|---|---|
| `prepare_evalution.py` | Misspelled legacy preparation-script path | File is zero bytes and the functional script is `prepare_evaluation.py`. No in-project references to the misspelled path were found. | External notes, shell history, IDE tasks, or a launcher may still use this exact name. Confirm references outside this repository before removal. |
| `__pycache__/api.cpython-314.pyc` | Compiled Python bytecode cache | Regenerable interpreter cache, not imported as source. | Negligible; Python recreates it. |
| `wanda_agent/__pycache__/*.pyc` | Compiled package bytecode | Regenerable cache. | Negligible; recreated on import. |
| `wanda_agent/rag/__pycache__/*.pyc` | Compiled RAG bytecode | Regenerable cache. | Negligible; recreated on import. |
| `wanda_agent/tools/__pycache__/*.pyc` | Compiled tool bytecode | Regenerable cache. | Negligible; recreated on import. |

## VERIFY

| Relative path | Purpose | Why uncertain / dependencies | Risk if removed |
|---|---|---|---|
| `wanda_agent/.adk/session.db` | Local ADK session state | Generated local state, not referenced directly in project source; may be owned/managed by ADK. | Could erase local conversation/session history. Preserve unless the user confirms it is disposable. |
| `.venv/` (entire directory) | Installed Python runtime and tools | Machine-local generated environment, not source; no dependency manifest exists to recreate exact versions. | Removing it may prevent Wanda/evaluation commands from running and could require network package/model retrieval. Do not remove until a reproducible dependency file and replacement environment are verified. |
| Dependency manifest (absent) | Reproducible package declaration | No requirements/pyproject/lock file found. Imports imply dependencies including FastAPI, Google ADK/GenAI, ChromaDB, Sentence Transformers, PyMuPDF, LangChain text splitters, and python-dotenv. | Not a current file candidate; this absence is a maintainability/reproducibility gap. |
| `wanda_agent/data/evaluation_dataset.json.bak` | Backup | Its content is older and labels are intentionally superseded, but it may be required for audit trail. | Deletion would remove the original-label comparison/rollback record. |
| `chunks_catalog.json` | Snapshot | Its source is Chroma and it can be regenerated, but it is useful for offline audit and currently has no automated freshness marker. | Removal loses a convenient offline content catalog and any snapshot comparison. |

## Dependency and reference analysis

- Runtime chain: `api.py` → `wanda_agent.rag.ingestion`; `wanda_agent/__init__.py` → `agent.py` → `tools/rag_tools.py` → `rag/retriver.py` → `rag/ingestion.py`.
- `evaluate_retrieval.py` loads `advanced_retrieval.py` directly and reads the dataset plus Chroma. It does not need the ADK agent module. It imports the installed Chroma and Sentence Transformers dependencies through the optional retrieval module.
- `prepare_evaluation.py` imports `wanda_agent.rag.ingestion` using normal package import; because `wanda_agent/__init__.py` imports the agent, this path can initialize ADK as a side effect. This is a dependency coupling concern, not evidence that either file is obsolete.
- `diagnose_career_retrieval.py` reads Chroma, uploads, and the evaluation dataset; writes the diagnosis report if run.
- `export_chunks.py` reads Chroma and writes `chunks_catalog.json`.
- `test_gemini.py` reads `wanda_agent/.env` and makes Gemini network/API requests.
- The registry only lists one of the four files currently present in `uploads/`, while Chroma metadata and evaluation validation may reference others. This makes uploaded PDFs and Chroma data unsuitable cleanup candidates even though registry bookkeeping is incomplete.
- No in-project references were found to the empty `prepare_evalution.py`; that does not rule out external launchers.
- No test framework/configuration was found. `test_gemini.py` is a manual live API smoke test, not a local automated test suite.
- `.venv` contains Python 3.14.3 and is the available command environment. Without a dependency manifest, package and runtime compatibility cannot be recreated confidently from source alone.

## Potential risks of removing candidates

- Removing the empty misspelled script is low risk inside the repository but may break external commands using the typo.
- Removing bytecode caches has negligible risk; imports regenerate them.
- Removing diagnostic scripts/reports or the catalog would discard reproducibility and evidence rather than break serving.
- Removing the dataset backup would discard the original labels and audit trail.
- Removing `.adk/session.db` may erase local state.
- Removing `.venv` may make the project unusable until dependencies and cached model weights are reinstalled.
- Removing any upload or Chroma file risks document loss or index corruption; none are classified as removal candidates.

## Recommended cleanup order

1. Keep the runtime chain, `.env`, registry, uploads, and Chroma directory intact.
2. Add and verify a dependency manifest in a separate maintenance task before considering `.venv` disposal.
3. Decide whether historical evidence should remain in the repository or move to a deliberate archive location; preserve both reports and the original dataset backup until that decision is made.
4. Confirm external references to `prepare_evalution.py`; only then consider removing the empty typo file.
5. Remove `__pycache__` directories only during an explicitly authorized cleanup; they are safely regenerable.
6. Retain `.adk/session.db` unless its owner confirms the state can be discarded.
7. If retaining `chunks_catalog.json`, label it as a snapshot with a generation timestamp/collection identity in a future update; do not confuse it with the live Chroma collection.

## Proposed final project structure

```text
Wanda/
├── api.py
├── evaluate_retrieval.py
├── prepare_evaluation.py
├── diagnose_career_retrieval.py
├── export_chunks.py
├── test_gemini.py
├── docs/
│   ├── duplicate_aware_retrieval_evaluation.md
│   └── career_milestones_retrieval_diagnosis.md
├── archive/
│   ├── chunks_catalog.json
│   └── evaluation_dataset.json.bak
├── wanda_agent/
│   ├── __init__.py
│   ├── agent.py
│   ├── tools/
│   │   └── rag_tools.py
│   ├── rag/
│   │   ├── ingestion.py
│   │   ├── retriver.py
│   │   └── advanced_retrieval.py
│   ├── data/
│   │   ├── documents.json
│   │   ├── evaluation_dataset.json
│   │   ├── uploads/
│   │   └── chroma_db/
│   ├── .env
│   ├── .gitignore
│   └── .adk/                # retain local session state where needed
├── .venv/                   # local only until dependencies are reproducible
└── wanda_cleanup_audit.md
```

The proposed `docs/` and `archive/` paths are recommendations only; no files were moved. A future organization change should update references and be reviewed separately.
