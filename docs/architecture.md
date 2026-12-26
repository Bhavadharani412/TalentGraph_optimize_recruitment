# Architecture

This document describes how TalentGraph AI is structured, how data moves through it, and why the main design decisions were made. Algorithms, formulas, configuration and API details live in [system_documentation.md](system_documentation.md); local setup and workflows live in [development.md](development.md).

## 1. Scope

TalentGraph AI ranks candidate profiles for a single role definition (Senior AI Engineer, Redrob AI) and exposes the ranking through a REST API and a React dashboard. The implemented system is a **single-process FastAPI service over an in-memory candidate cache and an exact FAISS index**, fed by an offline ingestion script that persists candidates and embeddings in SQLite.

Resume/JD parsing, a candidate knowledge graph, and career-growth or leadership scoring are **not implemented**. They are tracked as proposals in [roadmap.md](roadmap.md).

## 2. System Overview

```mermaid
flowchart TD
    subgraph Offline["Offline ingestion (backend/scripts/ingest.py)"]
        Raw["candidates.jsonl or sample_candidates.json"] --> HP["is_honeypot()"]
        Raw --> Emb["build_candidate_text() + all-MiniLM-L6-v2"]
        HP --> Score["evaluate_candidate()"]
        Emb --> Score
    end

    subgraph Store["SQLite (backend/database/candidates.db)"]
        Cand[("candidates")]
        Vec[("candidate_embeddings")]
        Fb[("feedback")]
    end

    subgraph Service["FastAPI service (backend/app/main.py)"]
        Preload["Startup preloader"]
        Cache["CANDIDATES_CACHE (feature dicts)"]
        Faiss["FaissCandidateIndex (IndexFlatIP, 384-d)"]
        Rank["compute_dynamic_score()"]
        Routes["REST routes + /metrics"]
    end

    subgraph Shared["Shared scoring package (backend/scoring/)"]
        Feat["features.py"]
        Norm["normalization.py"]
        Scoring["scoring.py"]
        Hon["honeypot.py"]
        Embeds["embeddings.py"]
        Met["metrics.py"]
    end

    Cfg["backend/config/scoring_config.yaml via app/config.py"]
    UI["React 19 + Vite dashboard"]
    Eval["backend/eval/ (evaluate.py, optimize_ranking.py)"]

    Score --> Cand
    Score --> Vec
    Cand --> Preload
    Vec --> Preload
    Preload --> Cache
    Preload --> Faiss
    Cache --> Rank
    Faiss --> Rank
    Rank --> Routes
    Routes <--> UI
    Routes --> Fb
    Cfg --> Shared
    Eval --> Shared
    Service --> Shared
    Offline --> Shared
```

The `backend/scoring/` package is the single implementation of feature extraction, honeypot detection, normalization and scoring. Ingestion, the API and the evaluation tooling all import it, which guarantees that offline scores, live re-ranking and evaluation results come from the same code path (introduced in PR #1).

## 3. Components

| Component | Location | Responsibility |
| --- | --- | --- |
| Ingestion | `backend/scripts/ingest.py` | Reads JSONL or a JSON array, runs honeypot detection, computes a baseline score and reasoning, embeds each candidate against the default JD query, and writes `candidates` and `candidate_embeddings` rows in batches. |
| Feature extraction | `backend/scoring/features.py` | Converts a raw candidate record into a flat feature dictionary (skill flags, evaluation-keyword match, nice-to-have count, career penalties, activity recency, location text). |
| Honeypot auditor | `backend/scoring/honeypot.py` | Six deterministic consistency checks; flagged profiles are excluded from ranking. |
| Embeddings and index | `backend/scoring/embeddings.py` | Text construction, domain-concept expansion, `all-MiniLM-L6-v2` encoding, BLOB (de)serialization, exact cosine search through `FaissCandidateIndex`. |
| Normalization | `backend/scoring/normalization.py` | Weight normalization and bounded score combination. |
| Scorer | `backend/scoring/scoring.py` | Eligibility gates, factor scores, hybrid combination, template-based reasoning. |
| Configuration | `backend/app/config.py`, `backend/config/scoring_config.yaml` | Pydantic-validated scoring parameters, database path resolution. |
| API | `backend/app/main.py` | Cache and FAISS preload, filtering, dynamic re-ranking, pagination, CSV export, recruiter feedback. |
| Observability | `backend/scoring/metrics.py` | Prometheus counters, histogram and gauge, access-controlled `/metrics`. |
| Evaluation | `backend/eval/` | Offline Precision@10 and NDCG@10, Optuna weight optimization. |
| Dashboard | `frontend/src/` | Filters, weight sliders, ranked list, candidate dossier, feedback and CSV export. |

## 4. Data Flow

### 4.1 Ingestion

1. `ingest.py` reads `backend/database/candidates.jsonl`, then `candidates.jsonl` in the local challenge directory, then falls back to `sample_candidates.json` in the repository.
2. Each record passes through `is_honeypot()`. Flagged records are stored with `is_honeypot = 1` and a reason.
3. `build_candidate_text()` consolidates the current title, past role titles and skill names. `enrich_technical_text()` appends canonical domain phrases for known technology groups. The text is encoded into an L2-normalized 384-d vector.
4. `evaluate_candidate()` produces `base_score` and `base_reasoning` using the cosine similarity against `DEFAULT_JD_QUERY`.
5. Candidate rows, the raw JSON document and the 1,536-byte embedding BLOB are inserted in batches.

`base_score` is a snapshot computed with the configuration in effect at ingestion time. The API recomputes scores at request time and uses `base_reasoning` only as the explanation text.

### 4.2 Startup

On the FastAPI `startup` event the service ensures the `feedback` table exists and calls `preprocess_candidates()`:

1. Rows are loaded (with a `LEFT JOIN` onto `candidate_embeddings` when that table exists).
2. Each `raw_json` is parsed once and converted into a feature dictionary with `extract_candidate_features()`.
3. Missing embeddings are computed on the fly; all vectors are stacked and loaded into `FaissCandidateIndex`.
4. Cosine similarity to the default JD query is computed for the whole pool and stored as `semantic_score`.

If the `candidates` table does not exist and the database is the local default, the service seeds it from `sample_candidates.json` by calling the ingestion script.

### 4.3 Request path (`GET /api/candidates`)

```mermaid
sequenceDiagram
    participant UI as Dashboard
    participant API as FastAPI
    participant Cache as CANDIDATES_CACHE
    participant Faiss as FaissCandidateIndex
    participant Scorer as compute_dynamic_score

    UI->>API: filters, w_exp, w_skills, w_loc, w_beh, optional jd_query
    API->>API: normalize_weights()
    opt jd_query provided
        API->>Faiss: embed query, score_all()
        Faiss-->>API: cosine similarity for every candidate
    end
    loop every cached candidate
        API->>Cache: apply filters (honeypot, YOE, notice, location, skill, text)
        API->>Scorer: features, weights, semantic score
        Scorer-->>API: score or None (ineligible)
    end
    API->>API: heapq.nsmallest or full sort, then paginate
    API-->>UI: total, page, limit, candidates
```

No SQL is executed on this path; the SQLite secondary indexes created by ingestion (`idx_yoe`, `idx_score`, `idx_honeypot`, `idx_notice`, `idx_location`) only serve direct database queries. `GET /api/candidates/{id}` and the feedback endpoints are the only routes that touch SQLite per request.

### 4.4 Storage model

| Table | Purpose |
| --- | --- |
| `candidates` | Relational columns for filtering and inspection (`years_of_experience`, `location`, `notice_period_days`, `is_honeypot`, `base_score`, ...) plus the complete profile in `raw_json`. |
| `candidate_embeddings` | `candidate_id` and a 1,536-byte `float32` BLOB (384 dimensions). |
| `feedback` | Recruiter `rating` and `notes`, upserted per candidate. Created by the API at startup. |

## 5. Design Decisions and Trade-offs

| Decision | Rationale | Trade-off |
| --- | --- | --- |
| **Shared `scoring` package** (PR #1) | Ingestion, API and evaluation previously risked diverging. One implementation removes duplicated logic and makes evaluation results representative of production behavior. | Package-level imports require `backend/` on `sys.path`; scripts and tests insert it explicitly. |
| **Hybrid semantic and rule-based ranking** (PR #5, issue #4) | Keyword rules miss equivalent terminology (for example `Recommendation Systems` in place of `Pinecone`). Embeddings capture that, while the rule factors encode hard business constraints (location, notice period, tenure). | Embedding similarity is calibrated by the rule score rather than used raw, which couples the two signals and makes the semantic contribution less transparent than a plain weighted sum. |
| **Domain-concept expansion before encoding** | `all-MiniLM-L6-v2` under-represents very short skill lists. Appending canonical phrases lifts synonym pairs above the 0.65 test threshold. | The expansion table is hand-maintained and tuned to the AI/ML role. |
| **Exact `IndexFlatIP` over L2-normalized vectors** | Inner product equals cosine similarity and results are exact. At 100,000 vectors a full scoring pass takes single-digit milliseconds, so approximate indexes add complexity without benefit. | Memory and latency scale linearly with pool size. Beyond a few million vectors an approximate index would be needed. |
| **Request-time scoring from an in-memory cache** | Recruiter-adjustable weights require re-ranking on every request. Precomputing features at startup keeps each request to arithmetic over dictionaries. | Startup cost grows with the pool and every worker process holds its own copy of the cache and index. |
| **Bounded additive normalization** | Dividing `(weighted sum + bonus)` by `1 + max_bonus` keeps scores in `[0, 1]` without clipping, so strong candidates do not tie at `1.0`. | Absolute scores are compressed; only their ordering is meaningful. |
| **Deterministic honeypot rules with word-boundary regexes** | Reproducible, auditable and free of false positives such as `ola` in `Motorola Solutions`. | Rules are coarse; a fabricated profile that stays internally consistent is not detected. |
| **YAML configuration validated by Pydantic** (PR #11, issue #6) | Weights, boundaries and multipliers can be tuned and version-controlled without editing code; invalid values fail at load time. | Configuration is cached per process, so changes require a restart (see [system_documentation.md](system_documentation.md#5-scoring-configuration)). |
| **Offline-first model loading** | The encoder is loaded with `local_files_only=True` and falls back to a download only if the model is not cached. Inference runs on CPU. | First run on a clean machine needs network access. |
| **SQLite plus a raw JSON document column** | Zero-ops persistence, simple deployment, and no joins when a full dossier is requested. | Single-writer storage; unsuitable for concurrent multi-service writes. |
| **Heap-based top-K selection** | `heapq.nsmallest` avoids sorting the full result set when the requested page is small relative to the number of matches. | The benefit is limited for deep pagination, where the code falls back to a full sort. |
| **Prometheus with an access-controlled `/metrics`** (PR #3, issue #2) | Live latency, cache and honeypot signals for operators; scrape limited to loopback, RFC1918 or a token holder. | The private-range check trusts `X-Forwarded-For`, which must be set by a trusted proxy. |

## 6. Architectural Principles

These principles guided the implemented design. Each is tied to the code that enforces it.

- **Single source of truth.** Feature extraction, honeypot detection, normalization and scoring exist once in `backend/scoring/`.
- **Deterministic and reproducible.** Scoring uses no randomness. Ties are broken by `candidate_id`, evaluation and optimization splits use fixed seeds, and benchmarks replicate a fixed sample.
- **No hidden weights.** Every weight, boundary and multiplier is a named field in `scoring_config.yaml` and is validated on load. Recruiters can additionally override the four factor weights per request.
- **Evidence over assumptions.** The scorer only uses fields present in the candidate record. Missing values map to explicit fallbacks (for example `days_since_active = None` uses `days_since_active_missing_multiplier`).
- **Explainable output.** Each candidate carries a human-readable reasoning string and a `semantic_score` alongside the final score. The reasoning is a template over extracted features, not a model-generated explanation, so it describes the profile rather than the exact numeric contribution of each factor.
- **Prefer exclusion to guessing.** Candidates failing hard gates (consulting-only history, unreachable location, no core retrieval skills, honeypot) are excluded rather than assigned a low guess.
- **CPU-only and bounded memory.** No GPU or hosted LLM is required. Embeddings are persisted in SQLite and cached in process.
- **Fail early and explicitly.** Configuration is validated at load time, weight vectors are normalized with a defined fallback, and corrupt rows are logged and skipped during preload.
- **Small, testable modules.** Pure scoring helpers (`_compute_yoe_score`, `_compute_location_score`, `_compute_behavioral_score`) can be tested in isolation; behavior is covered by the suite described in [development.md](development.md#4-testing).

## 7. Security and Operational Notes

- CORS is restricted to `CORS_ORIGINS` (default `http://localhost:5173,http://127.0.0.1:5173`) and allows only `GET` and `POST`.
- `/metrics` is excluded from the OpenAPI schema and returns `403` to non-internal clients unless a valid `METRICS_API_KEY` is presented.
- The API has no authentication or authorization layer; it is intended to run behind a trusted network boundary.
- Feedback and ranking state are stored locally; there is no multi-tenant isolation.
