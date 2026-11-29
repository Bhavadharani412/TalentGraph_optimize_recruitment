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

Semantic Fit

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

Weighted Multi Factor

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