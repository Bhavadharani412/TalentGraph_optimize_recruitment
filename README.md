# TalentGraph AI — Candidate Discovery & Ranking System

TalentGraph AI is a candidate discovery and ranking system for a 100,000-candidate pool built for the founding Senior AI Engineer role at Redrob AI. It provides recruiter-adjustable four-factor rule-based scoring (experience, skills, location, availability/behavior), word-boundary honeypot/inconsistent-history detection, an in-memory cache, offline ranking evaluation (`Precision@10`, `NDCG@10`), and reproducible performance benchmarks.

## System Architecture

```mermaid
flowchart TD
    Data["candidates.jsonl"] --> Ingestion["scripts/ingest.py"]
    subgraph Scoring["Unified Scoring Package (backend/scoring/)"]
        HP["honeypot.py\nWord-Boundary Checks"]
        Feat["features.py\nFeature Extraction"]
        Norm["normalization.py\nBounded [0, 1] Normalization"]
        Score["scoring.py\n4-Factor Rule-Based Scorer"]
    end
    Ingestion --> Scoring
    Ingestion --> DB[("SQLite candidates.db")]
    DB --> Backend["FastAPI Server (app/main.py)"]
    Backend --> Scoring
    Backend --> MemoryCache["In-Memory Feature Cache"]
    MemoryCache --> API["REST Endpoints & Top-K Heap Selection"]
    API --> Frontend["React / Vite Dashboard"]
    EvalSet["eval/eval_set.json (50 Labeled Candidates)"] --> Eval["eval/evaluate.py\nPrecision@10 & NDCG@10"]
    Scoring --> Eval
```

## Folder Structure

```text
TalentGraph_optimize_recruitment/
├── backend/
│   ├── app/
│   │   ├── config.py
│   │   └── main.py
│   ├── scoring/
│   │   ├── __init__.py
│   │   ├── features.py
│   │   ├── honeypot.py
│   │   ├── metrics.py
│   │   ├── normalization.py
│   │   └── scoring.py
│   ├── eval/
│   │   ├── eval_set.json
│   │   └── evaluate.py
│   ├── scripts/
│   │   ├── benchmark.py
│   │   └── ingest.py
│   ├── tests/
│   │   ├── test_api.py
│   │   ├── test_eval_metrics.py
│   │   ├── test_honeypot.py
│   │   ├── test_observability.py
│   │   └── test_scoring.py
│   ├── requirements.txt
│   └── run.py
├── docs/
│   ├── architecture.md
│   ├── engineering_rules.md
│   ├── principles.md
│   ├── system_documentation.md
│   ├── tasks.md
│   └── vision.md
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   │   ├── CandidateDetail.jsx
│   │   │   ├── CandidateRow.jsx
│   │   │   └── DashboardStats.jsx
│   │   ├── App.jsx
│   │   ├── index.css
│   │   └── main.jsx
│   ├── index.html
│   ├── package.json
│   └── vite.config.js
└── README.md
```

## Key Engineering Highlights

- **Single Source of Truth (`backend/scoring/`)**: Shared feature extraction, word-boundary honeypot detection, bounded score normalization, and four-factor scoring across offline ingestion (`scripts/ingest.py`), runtime API (`app/main.py`), and offline evaluation (`eval/evaluate.py`).
- **Word-Boundary Honeypot & Keyword Matching**: Precompiled `(?<!\w)...(?!\w)` regexes with C-level substring pre-filters eliminate substring false positives (e.g., `"Motorola Solutions"` vs. `"ola"`, `"Credit Suisse"` / `"Accredited"` vs. `"cred"`, `"roadmap"` / `"heatmap"` vs. `"map"`).
- **Mathematically Consistent Normalization**: Normalizes `(weighted_sum + bonus) / (1.0 + max_bonus) * penalties` strictly into `[0.0, 1.0]`, avoiding top-end clipping ties at `1.0`.
- **Hardened API & Top-K Selection**: Explicit `CORS_ORIGINS` allowlist (`http://localhost:5173,http://127.0.0.1:5173`), structured exception logging, and `heapq.nsmallest` top-k selection for pagination and CSV export.
- **Real-Time Prometheus Observability (`backend/scoring/metrics.py`)**: Exposes HTTP latency histograms, status counters, cache hit/miss ratios, and honeypot flag counters at a secured `/metrics` endpoint.

## Monitoring

The backend instruments all HTTP requests and scoring operations with Prometheus metrics (`prometheus-client` & `prometheus-fastapi-instrumentator`):

- **HTTP Telemetry**: `http_requests_total{method, handler, status}`, `http_request_duration_seconds{method, handler}`
- **Business & Cache Telemetry**:
  - `talentgraph_cache_hits_total{endpoint}` / `talentgraph_cache_misses_total{endpoint}`
  - `talentgraph_honeypot_flags_total{source="detector"|"api_filter"}`
  - `talentgraph_candidates_scored_total`
  - `talentgraph_cache_candidates_loaded`
- **Securing `/metrics`**: By default, `GET /metrics` only permits scrapes from loopback/internal private IPs (`127.0.0.1`, `::1`, `10.0.0.0/8`, `172.16.0.0/12`, `192.168.0.0/16`) and returns `403 Forbidden` for external origins. In production, set `METRICS_API_KEY=<secret>` to require `Authorization: Bearer <secret>` (or `X-Metrics-Token: <secret>`).
- **1,000-Request Validation (`backend/tests/test_observability.py`)**: Simulated 1,000 concurrent/sequential API requests (`500` to `/api/candidates`, `500` to `/api/stats`) plus direct honeypot detector invocations in `4.580 s` (`4.580 ms/req` end-to-end) with 100% exact counter increments.

## Measured Metrics & Methodology

### Ranking Quality (50-Candidate Labeled Evaluation Set)

Evaluated via `python backend/eval/evaluate.py` against `backend/eval/eval_set.json` (50 candidates from `sample_candidates.json` labeled `Strong=2`, `Maybe=1`, `No=0` against `job_description.txt`):

| Metric | Value | Notes |
| --- | --- | --- |
| `Precision@10` (`Strong` + `Maybe`) | `0.60` | 6 candidates returned (all 6 relevant: 1 `Strong`, 5 `Maybe`) |
| `Precision@10` (`Strong` only) | `0.10` | 1 `Strong` candidate in the 50-candidate pool (`CAND_0000031`) |
| `NDCG@10` | `0.9409` | Exponential gain $(2^{\text{rel}} - 1) / \log_2(\text{rank} + 1)$ |

### 100k Performance Benchmark (Before vs. After)

Measured via `python backend/scripts/benchmark.py --count 100000 --warm-iters 20 --cold-iters 3` (replicating `sample_candidates.json` to 100,000 JSONL records, ingesting into SQLite, measuring RSS with `psutil`, and timing FastAPI `TestClient` with `time.perf_counter()`):

| Metric | Baseline (Before) | Current (After) | Change |
| --- | --- | --- | --- |
| Ingestion Time (100k) | `32.24 s` | `61.69 s` | `+29.45 s` (word-boundary validation) |
| SQLite DB Size | `595.84 MB` | `595.84 MB` | Unchanged |
| Cache Load Time | `13.01 s` | `32.98 s` | `+19.97 s` (precomputed search/location fields) |
| Cache RAM Delta | `226.64 MB` | `249.75 MB` | `+23.11 MB` (total RSS `306.99 MB`) |
| Cold API p50 / p95 | `13,736.09 ms` / `14,655.74 ms` | `33,083.77 ms` / `34,305.36 ms` | Includes cold cache load |
| Warm API p50 / p95 | `309.13 ms` / `320.04 ms` | `257.20 ms` / `270.00 ms` | **-16.8% p50** / **-15.6% p95** |
| Re-rank p50 / p95 | `294.97 ms` / `311.13 ms` | `248.59 ms` / `258.10 ms` | **-15.7% p50** / **-17.0% p95** |

## Running the Application & Verification

### 1. Ingest Data
Ensure `candidates.jsonl` is present in `backend/database/candidates.jsonl` (or the challenge folder), then run:
```bash
cd backend
python scripts/ingest.py
```

### 2. Start the Backend
```bash
cd backend
pip install -r requirements.txt
python run.py
```
The API runs at `http://127.0.0.1:8000` (configure allowed CORS origins via `CORS_ORIGINS` if needed).

### 3. Start the Frontend
```bash
cd frontend
npm install
npm run dev
```
The dashboard runs at `http://localhost:5173`.

### 4. Run Tests, Ranking Evaluation & Benchmarks
```bash
# Run unit and integration test suite (17 tests, including 1,000-request observability check)
pytest backend/tests -v

# Compute Precision@10 and NDCG@10 on the 50-candidate evaluation set
python backend/eval/evaluate.py

# Run reproducible 100k ingestion, RAM, cold/warm API, and re-ranking benchmark
python backend/scripts/benchmark.py --count 100000 --warm-iters 20 --cold-iters 3
```
