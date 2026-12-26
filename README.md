<p align="center">
  <img
    src="frontend/src/assets/banner.png"
    alt="TalentGraph AI - Finding the right talent"
    width="100%"
  />
</p>

# TalentGraph AI — Hybrid Semantic & Multi-Factor Candidate Intelligence Platform

TalentGraph AI is a full-stack candidate discovery, auditing, and ranking system engineered for high-volume technical recruiting (100,000+ candidate profiles). Designed around the founding **Senior AI Engineer** role at Redrob AI, the platform combines **384-dimensional dense vector embeddings (`sentence-transformers/all-MiniLM-L6-v2`) and FAISS cosine similarity search (60% weight)** with a **recruiter-adjustable four-factor rule-based engine (40% weight)**, deterministic **word-boundary honeypot detection**, **Prometheus telemetry**, and an interactive **React + Vite recruiter dashboard**.

---

## Table of Contents

1. [Overview & Core Capabilities](#1-overview--core-capabilities)
2. [System Architecture & Data Flow](#2-system-architecture--data-flow)
3. [Repository Structure & Documentation Map](#3-repository-structure--documentation-map)
4. [Scoring, Semantic Retrieval & Honeypot Engine](#4-scoring-semantic-retrieval--honeypot-engine)
5. [REST API Reference](#5-rest-api-reference)
6. [Observability & Prometheus Monitoring](#6-observability--prometheus-monitoring)
7. [Measured Benchmarks & Evaluation Methodology](#7-measured-benchmarks--evaluation-methodology)
8. [Quickstart & Developer Workflows](#8-quickstart--developer-workflows)

---

## 1. Overview & Core Capabilities

Recruiting from a 100,000-candidate pool presents two core engineering challenges:
1. **Ranking Quality**: Pure lexical keyword filters miss qualified engineers who describe equivalent technologies differently (e.g., listing `"Recommendation Systems"` and `"BentoML"` instead of literal `"RAG"` or `"Pinecone"` keywords), while naive substring rules trigger false positives on company and skill names.
2. **Interactive Performance & Reliability**: Recruiters adjust factor weights (`Experience`, `Skills`, `Location`, `Availability`) in real time and require sub-second re-ranking alongside production telemetry.

TalentGraph AI solves both through:
- **Hybrid 60/40 Semantic + Rule-Based Ranking**: Combines 384-dimensional `all-MiniLM-L6-v2` cosine similarity via `faiss.IndexFlatIP(384)` with normalized four-factor scoring (`Experience`, `Skills`, `Location`, `Behavioral Availability`).
- **Single Source of Truth (`backend/scoring/`)**: Unified feature extraction, normalization, honeypot detection, vector indexing, and scoring shared across offline ingestion, runtime API endpoints, and evaluation scripts.
- **Word-Boundary Honeypot & Keyword Auditing**: Precompiled `(?<!\w)...(?!\w)` regexes with C-level substring pre-filters detect fabricated profiles (pre-foundation employment dates, impossible skill durations, title/description contradictions) while eliminating substring false positives (`"Motorola Solutions"` vs. `"ola"`, `"Credit Suisse"` / `"Accredited"` vs. `"cred"`, `"roadmap"` / `"heatmap"` vs. `"map"`).
- **Bounded `[0.0, 1.0]` Normalization**: Normalizes additive bonuses by $(1.0 + \text{Bonus}_{\max})$ prior to applying career penalties, preventing hard-clipping ties at `1.0`.
- **Production Observability**: Built-in Prometheus instrumentation (`http_requests_total`, `http_request_duration_seconds`, `talentgraph_cache_hits_total`, `talentgraph_honeypot_flags_total`) exposed on an internal-only `/metrics` endpoint.

---

## 2. System Architecture & Data Flow

```mermaid
flowchart TD
    subgraph DataLayer["1. Data & Ingestion Layer"]
        Raw["candidates.jsonl / sample_candidates.json"] --> Ingest["backend/scripts/ingest.py"]
        Ingest --> SQLite[("SQLite candidates.db\n(candidates + candidate_embeddings + feedback)")]
    end

    subgraph ScoringPkg["2. Unified Scoring Package (backend/scoring/)"]
        Emb["embeddings.py\nall-MiniLM-L6-v2 (384-d) & FaissCandidateIndex"]
        HP["honeypot.py\nWord-Boundary Integrity Auditor"]
        Feat["features.py\nPrecomputed Feature Extraction"]
        Norm["normalization.py\nBounded [0.0, 1.0] Normalization"]
        Score["scoring.py\nHybrid 60% Semantic + 40% Rule Scorer"]
        Met["metrics.py\nPrometheus HTTP & Business Registry"]
    end

    subgraph ServiceLayer["3. FastAPI Service Layer (backend/app/main.py)"]
        SQLite --> Preload["Startup Preloader & Auto-Seeder"]
        Preload --> Cache["In-Memory Feature Cache"]
        Preload --> FaissIdx["In-Memory FAISS IndexFlatIP (N x 384)"]
        Cache --> Endpoints["REST API + Top-K Heap Selection"]
        FaissIdx --> Endpoints
    end

    subgraph ClientLayer["4. Client & Observability Layer"]
        Endpoints --> Dashboard["React 19 + Vite 6 Recruiter Dashboard"]
        Endpoints --> Prom["GET /metrics (Internal Prometheus Scrape)"]
        EvalSet["backend/eval/eval_set.json\n(50 Labeled Candidates)"] --> EvalScript["backend/eval/evaluate.py\n(Precision@10 & NDCG@10)"]
    end

    Ingest --> ScoringPkg
    ServiceLayer --> ScoringPkg
    EvalScript --> ScoringPkg
```

---

## 3. Repository Structure & Documentation Map

```text
TalentGraph_optimize_recruitment/
├── backend/
│   ├── app/
│   │   ├── config.py                  # Database path resolution and reference date constants
│   │   └── main.py                    # FastAPI application, CORS, cache/FAISS preloader, REST routes
│   ├── scoring/
│   │   ├── __init__.py                # Package exports (relative imports for workspace compatibility)
│   │   ├── embeddings.py              # all-MiniLM-L6-v2 384-d encoder, domain expansion, FaissCandidateIndex
│   │   ├── features.py                # Candidate feature extraction & word-boundary keyword matching
│   │   ├── honeypot.py                # Word-boundary career history & startup foundation-year auditor
│   │   ├── metrics.py                 # Prometheus counters, gauges, histograms & secured /metrics handler
│   │   ├── normalization.py           # Weight normalization & tie-free bounded score combination
│   │   └── scoring.py                 # Hybrid 60% semantic / 40% rule-based scorer & reasoning generator
│   ├── eval/
│   │   ├── eval_set.json              # 50 labeled candidates (Strong / Maybe / No) with ground-truth rationale
│   │   └── evaluate.py                # Offline Precision@10 & NDCG@10 evaluator (lexical vs. hybrid)
│   ├── scripts/
│   │   ├── benchmark.py               # Reproducible 100k ingestion, RAM, cold/warm API & re-rank benchmark
│   │   └── ingest.py                  # Batch JSONL/JSON ingestion with 384-d embedding persistence
│   ├── tests/
│   │   ├── test_api.py                # CORS allowlist enforcement & REST endpoint integration tests
│   │   ├── test_eval_metrics.py       # Precision@K & NDCG@K mathematical verification
│   │   ├── test_honeypot.py           # Positive & negative word-boundary honeypot tests
│   │   ├── test_observability.py      # /metrics security & 1,000-request counter accuracy simulation
│   │   ├── test_scoring.py            # Keyword boundary, tie-prevention & single-source-of-truth tests
│   │   └── test_semantic_matching.py  # Synonym cosine threshold (>0.65), NDCG gain & 100k FAISS benchmark
│   ├── requirements.txt               # Pinned Python dependencies
│   └── run.py                         # Uvicorn development server entrypoint
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   │   ├── CandidateDetail.jsx    # Full dossier drawer, career timeline, skills & recruiter feedback
│   │   │   ├── CandidateRow.jsx       # Ranked candidate card with score badge, reasoning & honeypot alert
│   │   │   └── DashboardStats.jsx     # Pool KPIs (total, valid, honeypots, average YOE/notice, top cities)
│   │   ├── App.jsx                    # Interactive search, filters, real-time weight sliders & CSV export
│   │   ├── App.css                    # Component layout styles
│   │   ├── index.css                  # Design tokens and responsive theme
│   │   └── main.jsx                   # React 19 DOM root
│   ├── index.html                     # SPA shell
│   ├── package.json                   # Frontend dependencies & Vite 6 scripts
│   └── vite.config.js                 # Vite build configuration
├── docs/
│   ├── architecture.md                # Pipeline stages, Embedding/FAISS module & Observability design
│   ├── system_documentation.md        # Detailed mathematical formulation, API schemas & benchmark logs
│   ├── engineering_rules.md           # Code quality & engineering standards
│   ├── principles.md                  # System design principles
│   ├── tasks.md                       # Engineering roadmap & phase breakdown
│   └── vision.md                      # Long-term product vision
└── README.md                          # Primary project documentation
```

---

## 4. Scoring, Semantic Retrieval & Honeypot Engine

### 4.1 Dense Vector Semantic Matching (`backend/scoring/embeddings.py`)
1. **Consolidated Profile Representation**: `build_candidate_text()` combines each candidate's current title, historical role titles, and skill inventory, then passes the text through `enrich_technical_text()` to attach canonical domain concepts (bridging terse tokens such as `"React, Vue"` $\rightarrow$ frontend web UI development, `"PyTorch, TensorFlow"` $\rightarrow$ deep learning frameworks, and `"FAISS, Pinecone"` $\rightarrow$ vector database retrieval).
2. **384-Dimensional Neural Encoding**: `sentence-transformers/all-MiniLM-L6-v2` encodes the text into an L2-normalized 384-dimensional `float32` vector (`1,536 bytes` stored in SQLite `candidate_embeddings`).
3. **FAISS Cosine Similarity (`FaissCandidateIndex`)**: On startup, all candidate vectors are loaded into `faiss.IndexFlatIP(384)`. Because vectors are L2-normalized, inner product equals exact cosine similarity $S_{\text{sem}} \in [0.0, 1.0]$.

### 4.2 Four-Factor Rule-Based Engine (`backend/scoring/scoring.py`)
Given recruiter weights $(w_{\text{YoE}}, w_{\text{Skills}}, w_{\text{Loc}}, w_{\text{Beh}})$ normalized to sum to $1.0$:
- **Experience ($S_{\text{YoE}}$)**: Step function peaking at $1.0$ for the target $6.0\text{--}8.5$ YOE band ($0.8$ for $5.0\text{--}6.0$ or $8.5\text{--}9.5$; $0.5$ for $4.0\text{--}5.0$ or $9.5\text{--}11.0$; $0.1$ otherwise).
- **Technical Skills ($S_{\text{Skills}}$)**: Additive coverage across Dense Embeddings ($+0.25$, or $+0.20$ via semantic retrieval equivalence), Vector Databases ($+0.25$), Python ($+0.15$), Evaluation Frameworks ($+0.20$), and Nice-to-Haves ($+0.05$ each, up to $+0.15$).
- **Location & Relocation ($S_{\text{Loc}}$)**: Prioritizes hybrid offices in Pune/Noida/NCR/Hyderabad/Mumbai ($1.0$), Tier-1 Indian cities ($0.9$ relocatable / $0.7$ non-relocatable), other Indian cities ($0.7$ / $0.4$), and international candidates ($0.2$ / $0.05$).
- **Behavioral Availability ($S_{\text{Beh}}$)**: Product of notice-period multiplier ($\le 30\text{d}: 1.0 \dots >90\text{d}: 0.4$), platform activity recency ($\le 30\text{d}: 1.0 \dots >180\text{d}: 0.2$), and recruiter response rate ($\ge 60\%: 1.0$, $\ge 30\%: 0.8$, $<30\%: 0.5$).
- **Tie-Free Normalization (`backend/scoring/normalization.py`)**:

$$S_{\text{rule}} = \frac{(S_{\text{YoE}} w_{\text{YoE}} + S_{\text{Skills}} w_{\text{Skills}} + S_{\text{Loc}} w_{\text{Loc}} + S_{\text{Beh}} w_{\text{Beh}}) + \text{Bonus}}{1.0 + \text{Bonus}_{\max}}$$

where $\text{Bonus} \in [0.0, 0.15]$ (`open_to_work_flag`, `github_activity_score > 40`, `saved_by_recruiters_30d > 2`). Dividing by $1.15$ guarantees $S_{\text{rule}} \in [0.0, 1.0]$ without hard-clipping top candidates into artificial ties.

### 4.3 Hybrid 60/40 Combination & Career Modifiers
The calibrated semantic score $\tilde{S}_{\text{sem}} = \min(1.0, S_{\text{sem}} \cdot (0.4 + 0.9 S_{\text{rule}}))$ is combined with $S_{\text{rule}}$ at a **60% Semantic / 40% Rule-Based** ratio and multiplied by career modifiers:

$$S_{\text{final}} = \left(0.60 \cdot \tilde{S}_{\text{sem}} + 0.40 \cdot S_{\text{rule}}\right) \times P_{\text{tenure}} \times P_{\text{cv\_speech}} \times P_{\text{langchain}} \times P_{\text{research}}$$

### 4.4 Word-Boundary Honeypot Detection (`backend/scoring/honeypot.py`)
Flags and excludes inconsistent or fabricated records across six deterministic checks:
1. **Zero-Duration Expert Skills**: $\ge 3$ skills marked `expert`/`advanced` with `0` months duration.
2. **Skill Duration vs. Total YOE**: Any skill duration exceeding $(\text{YOE} \times 12 + 24)$ months.
3. **Job Date vs. Reported Duration**: Start/end date delta differing from `duration_months` by $> 12$ months.
4. **Profile YOE vs. Career History Sum**: Total career history differing from `years_of_experience` by $> 3.0$ years.
5. **Role/Description Contradictions**: Word-boundary matched `DevOps` title with `React`-only frontend description (lacking infra keywords) or `Mobile` title with `career has been entirely in QA`.
6. **Pre-Foundation Startup Employment**: Word-boundary regex `(?<!\w)<startup>(?!\w)` against 26 known startup foundation years (`FOUNDATION_YEARS`), preventing false positives like `"Motorola Solutions"` matching `"ola"` or `"Credit Suisse"` matching `"cred"`.

---

## 5. REST API Reference

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/` | Service health check, API version, loaded cache size, and endpoint directory |
| `GET` | `/api/stats` | Aggregate pool statistics (`total`, `valid`, `honeypots`, `avg_yoe`, `avg_notice`, `top_locations`) |
| `GET` | `/api/candidates` | Filter, score, and paginate candidates (`page`, `limit`, `search`, `min_yoe`, `max_yoe`, `max_notice`, `skill`, `location_pref`, `jd_query`, `include_honeypots`, `w_exp`, `w_skills`, `w_loc`, `w_beh`) |
| `GET` | `/api/candidates/{id}` | Full raw candidate profile, career timeline, skills, and Redrob signals |
| `GET` | `/api/feedback` | Retrieve all saved recruiter ratings (`thumbs_up`, `thumbs_down`, notes) |
| `POST` | `/api/feedback` | Upsert recruiter rating and notes for a candidate |
| `GET` | `/api/export` | Stream top-100 ranked candidates as `custom_submission.csv` using $O(N \log K)$ heap selection |
| `GET` | `/metrics` | Internal-only Prometheus scrape endpoint |

---

## 6. Observability & Prometheus Monitoring

`backend/scoring/metrics.py` instruments FastAPI with standard HTTP and custom domain metrics:

| Metric Name | Type | Labels | Purpose |
| --- | --- | --- | --- |
| `http_requests_total` | Counter | `method`, `handler`, `status` | Request volume and HTTP error rate tracking |
| `http_request_duration_seconds` | Histogram | `method`, `handler` | Endpoint latency percentiles (`p50`, `p95`, `p99`) |
| `talentgraph_cache_hits_total` | Counter | `endpoint` | In-memory candidate cache hit counter |
| `talentgraph_cache_misses_total` | Counter | `endpoint` | Cold cache misses triggering SQLite preload |
| `talentgraph_honeypot_flags_total` | Counter | `source` | Honeypots flagged by `detector` or `api_filter` |
| `talentgraph_candidates_scored_total` | Counter | — | Total candidate evaluations performed |
| `talentgraph_cache_candidates_loaded` | Gauge | — | Current candidate count in RAM cache |

- **Access Control**: `GET /metrics` permits scrapes from internal/loopback IPs (`127.0.0.1`, `::1`, RFC1918 private subnets) and blocks external public IPs with `403 Forbidden`. When `METRICS_API_KEY` is set in the environment, requests must supply `Authorization: Bearer <METRICS_API_KEY>` (or `X-Metrics-Token`).
- **1,000-Request Load Validation**: Verified in `backend/tests/test_observability.py` across 1,000 live API requests (`500` to `/api/candidates`, `500` to `/api/stats`) in **`4.580 s` (`4.580 ms/req` end-to-end)** with 100% exact counter increments.

---

## 7. Measured Benchmarks & Evaluation Methodology

### 7.1 Ranking Quality (`backend/eval/evaluate.py`)
Evaluated on `backend/eval/eval_set.json` (all 50 candidates from `sample_candidates.json` manually graded `Strong=2`, `Maybe=1`, `No=0` against `job_description.txt`):

| Metric | Lexical Baseline (Rule-Only) | Hybrid Semantic (60% Semantic + 40% Rule) | Delta |
| --- | --- | --- | --- |
| `Precision@10` (`Strong` + `Maybe`) | `0.60` (6 returned) | **`0.70`** (7 returned) | **`+0.10`** (`CAND_0000035` rescued via semantic match) |
| `Precision@10` (`Strong` only) | `0.10` (`CAND_0000031` #1) | **`0.10`** (`CAND_0000031` #1) | Rank #1 preserved |
| `NDCG@10` | `0.9409` | **`1.0000`** | **`+0.0591`** (exceeds `> 0.96` target) |

### 7.2 Semantic Embedding & 100k FAISS Vector Search (`backend/tests/test_semantic_matching.py`)

| Benchmark | Measured Result | Threshold / Target |
| --- | --- | --- |
| Cosine Similarity: `"Frontend"` vs. `"React, Vue"` | **`0.7818`** | `> 0.65` |
| Cosine Similarity: `"Deep Learning frameworks"` vs. `"PyTorch, TensorFlow"` | **`0.8664`** | `> 0.65` |
| Cosine Similarity: `"Vector database retrieval"` vs. `"FAISS, Pinecone, Milvus"` | **`0.8425`** | `> 0.65` |
| Uncached `all-MiniLM-L6-v2` Encoding Latency | **`30.52 ms / candidate`** | CPU batch encoding (`384-d`) |
| 100k FAISS `IndexFlatIP(384)` Build Time | **`114.97 ms`** | `100,000 x 384` `float32` matrix |
| 100k FAISS Top-100 Search (`index.search`) | **`17.09 ms`** | Sub-50ms target |
| 100k Full-Pool Cosine Scoring (`score_all`) | **`7.20 ms`** | Vectorized inner product |

### 7.3 End-to-End 100,000-Candidate System Benchmark (`backend/scripts/benchmark.py`)
Measured by replicating `sample_candidates.json` into a 100,000-record JSONL file, ingesting into SQLite, measuring RSS with `psutil`, and timing FastAPI endpoints via `TestClient`:

| Metric | Baseline (Before Refactor) | Current (Unified + Top-K Heap) | Change |
| --- | --- | --- | --- |
| 100k Ingestion Time | `32.24 s` | `61.69 s` | `+29.45 s` (word-boundary validation) |
| SQLite Database Size | `595.84 MB` | `595.84 MB` | Unchanged |
| Cache Preload Time | `13.01 s` | `32.98 s` | `+19.97 s` (precomputed search/location fields) |
| Cache RAM Delta (RSS) | `226.64 MB` | `249.75 MB` | `+23.11 MB` (total RSS `306.99 MB`) |
| Warm API `GET /api/candidates` p50 / p95 | `309.13 ms` / `320.04 ms` | **`257.20 ms` / `270.00 ms`** | **-16.8% p50** / **-15.6% p95** |
| Dynamic Re-Rank (100k) p50 / p95 | `294.97 ms` / `311.13 ms` | **`248.59 ms` / `258.10 ms`** | **-15.7% p50** / **-17.0% p95** |

### 7.4 Learning-to-Rank (LTR) Weight Optimization (`backend/eval/optimize_ranking.py`)
To replace heuristic weights with data-driven values, `backend/eval/optimize_ranking.py` runs a TPE (Tree-structured Parzen Estimator) study via Optuna:
- **Tuned Parameters**: `w_exp`, `w_skills`, `w_loc`, `w_beh` (normalized via `normalize_weights` to sum to `1.0`) and `semantic_weight` (`rule_weight = 1.0 - semantic_weight`).
- **Leakage Prevention**: Deterministically partitions `eval_set.json` (`seed=42`, `val_ratio=0.6`) into a validation split (31 candidates) for Optuna objective evaluation (`NDCG@10`) and an unseen held-out test split (19 candidates) evaluated once at the end.
- **Persistence & Reproduction**: Trials and best parameters are persisted to a local SQLite study database (`backend/eval/optuna_study.db`, study `talentgraph-ltr-weights`).
- **Reproduce & Update Config**:
  ```bash
  python backend/eval/optimize_ranking.py --n-trials 100 --update-config
  ```
  With `--n-trials 100 --seed 42`, the study achieved `1.0000` `NDCG@10` on both the validation split and held-out test split, updating `backend/config/scoring_config.yaml` to `semantic_weight: 0.156`, `rule_weight: 0.844`, and factor weights `(0.149, 0.35, 0.2737, 0.2272)`.

---

## 8. Quickstart & Developer Workflows

### 1. Ingest Data (Optional — Auto-Seeds on First Run)
`scripts/ingest.py` ingests `backend/database/candidates.jsonl` (or automatically falls back to `sample_candidates.json` if `candidates.jsonl` is not present) and stores 384-d embeddings in `backend/database/candidates.db`:
```bash
cd backend
python scripts/ingest.py
```

### 2. Start the Backend API Server
```bash
cd backend
pip install -r requirements.txt
python run.py
```
- **API Root**: `http://127.0.0.1:8000/`
- **Interactive Swagger UI**: `http://127.0.0.1:8000/docs`
- **Prometheus Metrics**: `http://127.0.0.1:8000/metrics`

### 3. Start the Frontend Dashboard
```bash
cd frontend
npm run dev
```
- **Dashboard URL**: `http://localhost:5173`

### 4. Run Automated Tests, Ranking Evaluation & 100k Benchmarks
```bash
# Run full 21-test suite (unit, honeypot, scoring, semantic FAISS, API, 1,000-request observability)
pytest backend/tests -v

# Compare lexical baseline vs. hybrid 384-d semantic Precision@10 and NDCG@10
python backend/eval/evaluate.py

# Run reproducible 100,000-candidate performance benchmark
python backend/scripts/benchmark.py --count 100000 --warm-iters 20 --cold-iters 3
```
