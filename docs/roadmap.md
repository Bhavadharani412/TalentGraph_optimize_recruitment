# Roadmap

Engineering history, known gaps and planned work for TalentGraph AI. Items are grouped by status so that implemented behavior, limitations and proposals are never mixed. System details are in [system_documentation.md](system_documentation.md) and [architecture.md](architecture.md).

```mermaid
flowchart LR
    M0["MVP: rule-based ranking, API, dashboard"] --> M1["PR #1: unified scoring, evaluation"]
    M1 --> M2["PR #3: Prometheus observability"]
    M2 --> M3["PR #5: embeddings + FAISS hybrid"]
    M3 --> M4["PR #11: YAML configuration"]
    M4 --> M5["PR #12: Optuna weight optimization"]
    M5 --> N1["Next: close limitations (section 2)"]
    N1 --> N2["Later: proposals (section 3)"]
```

## 1. Completed Milestones

| Milestone | Delivered | Verification recorded in the PR |
| --- | --- | --- |
| **MVP** (`00f808a`) | FastAPI service, SQLite ingestion, rule-based four-factor scoring, honeypot checks, React dashboard with weight sliders, feedback and CSV export. | None |
| **PR #1**: unified scoring architecture | `backend/scoring/` package shared by ingestion and API; word-boundary matching for honeypot, evaluation keywords and consulting-company detection; bounded score normalization; explicit CORS allowlist; heap-based top-K; offline evaluation (`eval_set.json`, `evaluate.py`); `benchmark.py`. | 15 tests; lexical Precision@10 0.60 and NDCG@10 0.9409; warm API p50 309.13 ms to 257.20 ms |
| **PR #3**: observability (issue #2) | `prometheus-fastapi-instrumentator`, custom cache, honeypot and scoring metrics, access-controlled `/metrics`, optional `METRICS_API_KEY`. | 17 tests; exact counter increments over 1,000 requests |
| **PR #5**: semantic retrieval (issue #4) | `all-MiniLM-L6-v2` embeddings with domain expansion, `candidate_embeddings` table, exact FAISS cosine index, hybrid 60/40 scoring, optional `jd_query`. | 21 tests; synonym cosine 0.78 to 0.87; NDCG@10 0.9409 to 1.0000; Precision@10 0.60 to 0.70 |
| **PR #11**: externalized configuration (issue #6) | `scoring_config.yaml`, Pydantic-validated loader with defaults, scoring modules refactored to consume it. | 26 tests; scoring adapts to a modified config |
| **PR #12**: weight optimization (issue #7) | Optuna TPE study over four factor weights and `semantic_weight`, deterministic validation and held-out split, SQLite study log, optimized weights written to the config. | 29 tests; NDCG@10 1.0000 on validation and held-out splits |

Issue references: #2 observability (PR #3), #4 semantic matching (PR #5), #6 configuration (PR #11), #7 optimization (PR #12). The PR #1 description does not reference an issue.

## 2. Current Limitations

Verified against the repository at the time of writing.

### Ranking and evaluation

- **Saturated evaluation.** The labeled set has 50 candidates with one `Strong` and six `Maybe`; only 7 candidates are eligible. `NDCG@10` reaches `1.0000` for the hybrid ranker, leaving no headroom to compare weightings. The Optuna study found its optimum at trial 0, so the shipped weights are one of many tied settings (see [system_documentation.md](system_documentation.md#7-weight-optimization-with-optuna)).
- **Weak held-out evidence.** The held-out split has 19 candidates, no `Strong` label and 2 eligible candidates, and it is drawn from the same pool used for development.
- **Manual labels.** Relevance grades were assigned by hand against a single job description; there is no inter-annotator agreement measure.
- **Single role.** Keyword groups (`EMBEDDINGS_SKILLS`, `VECTOR_DB_SKILLS`, evaluation and nice-to-have terms), `SERVICES_COMPANIES`, `FOUNDATION_YEARS` and the default JD query are defined in code for the Senior AI Engineer role and are not part of `scoring_config.yaml`. The dashboard does not expose `jd_query`.
- **Narrow embedding input.** Embeddings use the current title, past role titles and skill names only; summaries and role descriptions are not encoded. Domain expansion is a hand-maintained regex table.
- **Template explanations.** `generate_reasoning()` fills a two-sentence template and does not report per-factor contributions or risks. `base_reasoning` is stored at ingestion time.
- **Coarse honeypot rules.** Six heuristic checks; internally consistent fabricated profiles pass.

### Configuration

- **Optimized factor weights are not applied to live ranking.** `GET /api/candidates`, `GET /api/export` and the dashboard sliders default to `0.25 / 0.45 / 0.15 / 0.15` and pass them explicitly, overriding `factor_weights` in the YAML. The optimized factor weights affect ingestion and evaluation; the optimized `semantic_weight` affects all paths.
- **No hot reload.** Configuration and feature-level penalties are read once per process. Module constants such as `SEMANTIC_WEIGHT`, `RULE_WEIGHT` and `PREFERRED_CITIES` are snapshots taken at import.
- **`rule_weight` is redundant.** It is validated against `semantic_weight` but unused at runtime.
- **`--update-config` reformats the YAML** (comments and layout are lost), and the study database is git-ignored, so optimization runs are not versioned.

### Performance and scale

- **Stale benchmarks.** The 100,000-record measurements predate embeddings, FAISS and configuration changes. At that time cache load was 32.98 s and cold API p50 33.08 s; the 100k embedding matrix adds about 154 MB per copy. They have not been repeated.
- **Linear request cost.** Every request scores each cached candidate (about 250 ms at 100k records). The cache and index are per process and not shared between workers.
- **SQLite storage.** Single-writer, local file.

### Engineering hygiene

- `backend/app/config.py` contains a machine-specific absolute challenge database path, and `features.py` uses a fixed reference date (`2026-06-28`).
- The frontend API base URL is hard-coded to `http://127.0.0.1:8000`; the API has no authentication.
- `requirements.txt` mixes exact pins (including pre-release `pydantic==2.12.0b1`) with open lower bounds, and omits test and benchmark tools (`pytest`, `httpx`, `psutil`).
- FastAPI `@app.on_event("startup")` is deprecated in favor of lifespan handlers.
- `evaluate.py` prints a fixed `hybrid_semantic_60_40` mode label.
- There is no CI configuration in the repository; tests and evaluation are run manually.
- Tests require the challenge sample data and the MiniLM model.

## 3. Planned Enhancements

Everything in this section is **proposed and not implemented**.

### 3.1 Near term: close the gaps above

1. Load default factor weights from `scoring_config.yaml` in the API and dashboard so optimized weights reach live ranking.
2. Expand the labeled set (more candidates, several `Strong` per role) and add a metric or tie-aware objective that discriminates between weightings; evaluate on a held-out set that is not used for development.
3. Re-run `benchmark.py` on the current code and record cache load, memory and latency with embeddings enabled.
4. Add a dev requirements file, replace `on_event` with lifespan handlers, and make the database path and frontend API URL environment-configurable.
5. Add a configuration reload path and remove the unused `rule_weight` key or enforce it.
6. Return per-factor contributions in API responses and reasoning text.
7. Add CI to run the test suite on every pull request.

### 3.2 Longer term: hiring-intelligence extensions

These items come from the original product plan. They would extend the current ranker from structured candidate records to richer evidence about candidates and roles.

| Area | Proposal |
| --- | --- |
| Job understanding | Parse job descriptions into structured requirements (role, required and preferred skills, experience, domain) instead of a fixed default query. |
| Resume ingestion | Ingest PDF, DOCX and text resumes with extraction and normalization of titles, skills, dates and companies. |
| Career intelligence | Detect promotions, responsibility growth and project complexity from career history. |
| Leadership signals | Detect evidence of mentoring, ownership and cross-functional work. |
| Hiring readiness | Incorporate certifications, recent projects and employment continuity alongside the existing notice-period and activity signals. |
| Profile integrity | Extend honeypot checks to keyword stuffing, overlapping employment and duplicate projects. |
| Knowledge graph | Represent candidates, experience, projects and skills as linked entities. |
| Explainability | Strengths, gaps, risks and a confidence estimate per recommendation. |
| Recruiter workflow | Job-description and resume upload, candidate comparison, skill-gap view and use of stored feedback to refine ranking. |
| Platform | Authentication, job and candidate APIs, data versioning, and approximate vector indexes for pools well beyond 100,000 records. |

**Target outcomes** for these extensions are shorter recruiter screening time, higher shortlist quality and fewer false positives. None of these outcomes has been measured to date.
