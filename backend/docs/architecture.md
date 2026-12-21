# Architecture

RAGShield is a **modular monolith**: one FastAPI process, one React SPA, SQLite + ChromaDB + the local filesystem for state, and a local
Ollama server for generation. No queues, caches or databases beyond these (no Kafka/Redis/Postgres/Kubernetes by design).

```
 Browser ── React SPA (Vite build / nginx) ──/api/v1──►  FastAPI (Uvicorn)
                                                          │  middleware: CORS → security headers → body-size limit
                                                          ▼
                routes ─► services ─► ml (Ollama client, prompts, embeddings)
                                   ├─► retrieval (extract, chunk, Chroma store)
                                   ├─► evaluation (judge, datasets, stats)     SQLite   (metadata, runs, metrics log)
                                   ├─► security  (oracle, suites, tool guard)  ChromaDB (one cosine collection per KB)
                                   ├─► cache     (in-process semantic cache)   data/    (uploads, datasets, suites, HF cache)
                                   └─► db / core (config, errors, middleware)  Ollama   (generation + judging, HTTP)
```

## Backend packages (`backend/app`)
| Package | Responsibility |
|---|---|
| `api/` | `deps.py` builds the service container once per app; `routes/*` are thin: validate (Pydantic), call a service, return |
| `schemas/` | request/response models; the OpenAPI contract the frontend mirrors |
| `services/` | `knowledge_base`, `ingestion`, `rag`, `evaluation` (+ bias experiments), `security`, `cache`, `metrics`, `report` |
| `ml/` | `embeddings` (Sentence Transformers, lazy + locked), `llm_client` (Ollama, typed errors), `prompt_builder` (switchable mitigations) |
| `retrieval/` | `extraction` (PDF/TXT/MD, limits), `chunking` (overlap, page numbers), `vector_store` (Chroma, embedding-model guard) |
| `evaluation/` | `judge` (prompts + strict parsing), `dataset`, `stats` |
| `security/` | `file_validation`, `oracle` (deterministic), `suite` (validated JSON), `tool_guard` (deny-by-default) |
| `cache/` | `semantic_cache` (scoped, LRU, thread-safe) |
| `db/`, `core/` | SQLite schema + validated helpers; settings (validated at start), error types, middleware, logging |

## State
- **SQLite** (`data/ragshield.db`, foreign keys on, one connection per unit of work): `knowledge_bases`, `documents`, `evaluation_runs`, `evaluation_results`,
  `bias_experiments`, `security_runs`, `security_results`, `query_log` (every answered query: source, cache flags, latencies, tokens), `settings_kv` (persisted cache config).
- **ChromaDB** (`data/chroma`, embedded `PersistentClient` only): collection `kb_<uuid>`, cosine space, tagged with its embedding model; mixing models is refused.
- **Filesystem**: `uploads/<kb_id>/<uuid>.<ext>` (server-generated names), `evaluation/` datasets, `security-tests/` suites, `hf-cache/` (Docker).
- **Memory only**: the semantic-cache entries (lost on restart by design; config and metrics persist).

## Key flows
**Ingestion.** `POST /knowledge-bases/{id}/documents` → size middleware → `register` (validate extension/content, checksum de-dup, store, row `pending`) → **202**.
A background task runs `process`: `processing` → extract (page/char caps) → chunk → embed in batches → add to Chroma → `ready` (invalidates that KB's cache) or `failed` (error stored, vectors removed).
On startup, rows still `pending/processing` are failed and their partial vectors deleted; a document deleted mid-indexing leaves no orphans.

**Query.** validate → embed question → *semantic-cache lookup within an exact scope* (KB, model, prompt version, top-k + embedding model, access context) →
on miss: Chroma top-k → prompt (trusted instructions separate; excerpts delimited and labelled untrusted) → Ollama → sources (real chunk ids/pages/scores) → store in cache (generated answers only) → `query_log`.
`answer_source` is `generated`, `cached` or `no_context` (empty KB: the model is not called).

**Evaluation.** background task per run: for each case run the full RAG pipeline with the cache bypassed, then two judge calls (faithfulness, relevance) with JSON output and strict parsing.
Judge failures become `failed` cases (never a made-up score); empty KB → `skipped`. **Bias experiments** (position/verbosity/repeatability) reuse the judge and store every trial.

**Security.** the synthetic corpus is ingested into a dedicated KB (fixed chunking), each test runs through the real pipeline with a chosen mitigation config (cache bypassed),
a deterministic oracle assigns `success/failure/inconclusive/skipped` with evidence; `retest_of` reruns the identical suite (same checksum); `compare` produces transitions and residual vulnerabilities.

**Metrics/exports.** computed on demand from `query_log` and run tables; exports build JSON/CSV with caveat notes and CSV formula-injection protection.

## Cross-cutting
- **Config**: `RAGSHIELD_*` env vars (pydantic-settings), validated at startup (overlap < size, no wildcard CORS, positive limits, price pairs).
- **Errors**: typed `AppError`s → one JSON envelope; unexpected errors are logged and returned as a generic 500.
- **Concurrency**: sync endpoints run in Starlette's threadpool; slow work uses `BackgroundTasks` in the same process (single-process assumption); the embedding model loads once under a lock; SQLite connections are per call.
- **Security boundaries** are summarised in `SECURITY.md`; prompt-injection method in `docs/security-testing.md`.

## Design decisions and trade-offs
| Decision | Why | Cost |
|---|---|---|
| In-process background tasks, not a queue | zero extra infrastructure for a local tool | runs die with the process (recovered as failed), one process only |
| In-process semantic cache | no Redis needed for one process; trivially scoped | lost on restart; lookup is O(entries in scope) (~7 ms at 500, ~100 ms at 5,000) |
| Deterministic security oracle | repeatable, explainable evidence; no judge-of-the-judge | string rules can mislabel → explicit `inconclusive` class and an attack-rate *range* |
| LLM-judge prompts without anti-bias hints | the bias experiments measure the judge as configured | judge scores are noisy estimates (labelled everywhere) |
| Fixed corpus chunking for security | results independent of global chunk settings | corpus KB is rebuilt if settings/model change |
| Stdlib `sqlite3` + validated helpers | fewer dependencies, plain SQL | no ORM/migrations (schema is `CREATE IF NOT EXISTS`; additive changes only) |
| nginx same-origin proxy in Docker | no CORS, backend not published | one more container |

## Extending
- **New metric**: record it in `query_log`/results, aggregate in `metrics_service.overview`, add the key to the frontend `Metrics` type and a test (key-set tests pin the shape).
- **New security suite**: add a validated JSON file to `data/security-tests/` (categories, canary tokens, oracle criteria); it appears in the UI automatically.
- **Tools for the model**: route every call through `security/tool_guard.authorize` with a server-side policy; never derive permissions from retrieved text.
- **Different vector store / LLM**: `retrieval/vector_store.py` and `ml/llm_client.py` are the only adapters; services depend on their small interfaces.
