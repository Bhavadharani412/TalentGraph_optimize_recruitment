DOC=architecture

INPUT

JD
Resume Dataset

↓

INGESTION

PDF
JSONL
Markdown

↓

PARSING

Resume Parser
JD Parser

↓

NORMALIZATION

Titles
Skills
Dates
Companies

↓

KNOWLEDGE

Candidate Profile

Job Profile

Career Timeline

Project Graph

↓

FEATURE ENGINEERING

Semantic Fit (384-d all-MiniLM-L6-v2 Dense Embeddings)

Vector Search (FAISS IndexFlatIP Cosine Similarity)

Skill Coverage

Experience

Career Growth

Leadership

Ownership

Integrity

Availability

Hiring Readiness

↓

RANKING

Hybrid Weighted Scoring (60% Semantic Cosine Similarity + 40% Multi-Factor Rule-Based)

↓

EXPLAINABILITY

Reasons

Strengths

Weaknesses

Confidence

↓

OUTPUT

Top100

CSV

Dashboard

---

## Embedding & Vector Search Module (`backend/scoring/embeddings.py`)

```mermaid
flowchart LR
    Ingest["candidates.jsonl"] --> Consolidate["build_candidate_text()\nTitle + Roles + Skills + Domain Concepts"]
    Consolidate --> MiniLM["sentence-transformers/\nall-MiniLM-L6-v2 (384-d)"]
    MiniLM --> Blob[("SQLite candidate_embeddings\n1,536-byte float32 BLOB")]
    Blob --> Faiss["In-Memory FAISS IndexFlatIP\n(N x 384 L2-Normalized)"]
    JD["Incoming JD Query"] --> MiniLM
    MiniLM --> QueryVec["384-d Query Vector"]
    QueryVec --> Faiss
    Faiss --> Hybrid["Hybrid Scorer\n60% Semantic + 40% Rule-Based"]
```

* **Model**: `sentence-transformers/all-MiniLM-L6-v2` producing L2-normalized 384-dimensional `float32` vectors (`1,536 bytes` per candidate in SQLite `candidate_embeddings`).
* **Domain Concept Expansion**: `enrich_technical_text()` augments compact skill tokens (e.g., `"React, Vue"` $\rightarrow$ frontend UI engineering; `"PyTorch, TensorFlow"` $\rightarrow$ deep learning frameworks; `"FAISS, Pinecone"` $\rightarrow$ vector database retrieval) before neural encoding so synonym pairs exceed `0.65` cosine similarity (`0.7818` to `0.8664`).
* **FAISS Vector Search**: `FaissCandidateIndex` wraps `faiss.IndexFlatIP(384)` over L2-normalized vectors (where inner product equals exact cosine similarity). On 100,000 vectors (`384-d`), index construction takes **`89.94 ms`**, top-100 FAISS retrieval takes **`15.66 ms`**, and full-pool vectorized cosine scoring takes **`8.20 ms`**.
* **Hybrid Scoring (`scoring/scoring.py`)**: Combines **60% calibrated semantic cosine similarity** and **40% normalized four-factor rule-based score** multiplied by career/behavioral penalties, improving `NDCG@10` from **`0.9409`** (lexical baseline) to **`1.0000`** (`Precision@10` from **`0.60`** to **`0.70`**) on the 50-candidate evaluation set.

---

## Observability

TalentGraph AI exposes real-time Prometheus telemetry via `backend/scoring/metrics.py` and `prometheus-fastapi-instrumentator` to support live SLO validation, cache efficiency monitoring, and anomaly detection.

### Metrics Exposed (`GET /metrics`)

| Metric | Type | Labels | Description |
| --- | --- | --- | --- |
| `http_requests_total` | Counter | `method`, `handler`, `status` | Total HTTP requests processed by the FastAPI server |
| `http_request_duration_seconds` | Histogram | `method`, `handler` | Request latency distribution across buckets (`1ms` to `10s`) |
| `talentgraph_cache_hits_total` | Counter | `endpoint` | In-memory candidate cache hits on `/api/candidates`, `/api/stats`, `/api/export` |
| `talentgraph_cache_misses_total` | Counter | `endpoint` | In-memory cache misses requiring SQLite reload |
| `talentgraph_honeypot_flags_total` | Counter | `source` | Honeypot flags triggered during ingestion/detection (`detector`) or API filtering (`api_filter`) |
| `talentgraph_candidates_scored_total` | Counter | — | Total candidate records evaluated by the dynamic scorer |
| `talentgraph_cache_candidates_loaded` | Gauge | — | Current number of candidate profiles held in the RAM cache |

### Access Control & Trade-offs
* **Internal-Only Scrape Security**: `/metrics` is omitted from the public OpenAPI schema and restricted to loopback/private network addresses (`127.0.0.1`, `::1`, `localhost`, RFC1918 subnets) or requests carrying `Authorization: Bearer <METRICS_API_KEY>` (or `X-Metrics-Token`) when `METRICS_API_KEY` is set. Unauthorized external scrapes receive `403 Forbidden`.
* **Overhead**: Maintaining in-process Prometheus counters and histograms adds negligible memory footprint and `< 1 ms` per-request latency overhead (validated via 1,000-request simulation in `backend/tests/test_observability.py` at `4.58 ms/req` end-to-end).