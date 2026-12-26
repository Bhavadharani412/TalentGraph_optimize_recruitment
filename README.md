<p align="center">
  <img
    src="frontend/src/assets/banner.png"
    alt="TalentGraph AI - Finding the right talent"
    width="100%"
  />
</p>

# TalentGraph AI

Hybrid semantic and rule-based candidate ranking for technical recruiting, with a REST API, Prometheus telemetry and a React recruiter dashboard. The reference role is the founding **Senior AI Engineer** position at Redrob AI, and the system is built to rank pools of 100,000 candidate profiles on CPU.

## Overview

### Problem

Applicant tracking systems typically rank resumes by keyword overlap or text similarity. For recruiters this causes recurring problems:

- Qualified candidates are missed because they describe the same technology differently (for example `Recommendation Systems` instead of `Pinecone`).
- Naive substring matching creates false positives (`map` in `roadmap`, `ola` in `Motorola Solutions`), and fabricated or inconsistent profiles are ranked like genuine ones.
- Practical constraints such as location, notice period and recent activity are ignored or buried in a single opaque score.
- Rankings come without an explanation, so recruiters re-review candidates manually.

### Approach

TalentGraph AI treats ranking as a decision-support problem rather than a document-similarity problem. The question it targets is *which candidate is most likely to fit this role, and why*, answered from observable evidence in the candidate record. The current implementation combines:

1. **Semantic matching**: 384-dimensional `all-MiniLM-L6-v2` embeddings and an exact FAISS cosine index recover candidates whose wording differs from the job description.
2. **Rule-based scoring**: experience, skills, location and behavioral availability (notice period, activity recency, recruiter response rate) encode hiring constraints transparently.
3. **Integrity checks**: deterministic honeypot rules exclude inconsistent profiles.
4. **Configurable weights**: every weight and threshold is externalized to YAML and tuned with Optuna against a labeled evaluation set.

Extensions towards career-trajectory, leadership and knowledge-graph reasoning are proposals only; see the [roadmap](docs/roadmap.md).

## Key Features

- **Hybrid ranking.** A rule score is blended with a calibrated cosine similarity and multiplied by career penalties; scores are bounded to `[0, 1]` without clipping ties.
- **Recruiter-adjustable weights.** The four factor weights can be changed per request and the pool is re-ranked in the API process.
- **Custom JD queries.** `GET /api/candidates?jd_query=...` re-scores the pool against free-text criteria.
- **Honeypot detection.** Six word-boundary-safe consistency checks.
- **Explainable output.** Each result carries the final score, the semantic score and a reasoning string.
- **Externalized configuration.** [`backend/config/scoring_config.yaml`](backend/config/scoring_config.yaml) is validated by Pydantic models at load time.
- **Weight optimization.** An Optuna study tunes factor and hybrid weights on `NDCG@10` with a held-out split.
- **Observability.** Prometheus HTTP, cache and honeypot metrics on an access-controlled `/metrics`.
- **Recruiter dashboard.** Filters, weight sliders, candidate dossier, recruiter feedback and CSV export.

## Architecture Overview

```mermaid
flowchart LR
    Data["Candidate JSONL / JSON"] --> Ingest["scripts/ingest.py"]
    Ingest --> DB[("SQLite: candidates, embeddings, feedback")]
    DB --> API["FastAPI service: in-memory cache + FAISS index"]
    Cfg["scoring_config.yaml"] --> API
    API <--> UI["React dashboard"]
    API --> Prom["/metrics (Prometheus)"]
    Eval["eval/: evaluate.py, optimize_ranking.py"] --> Cfg
```

Ingestion, the API and the evaluation tools share one scoring implementation in `backend/scoring/`. See [docs/architecture.md](docs/architecture.md) for components, data flow and design trade-offs.

## Technology Stack

| Layer | Technology |
| --- | --- |
| API | Python 3.10+, FastAPI, Uvicorn, Pydantic, Pydantic Settings |
| Semantic retrieval | `sentence-transformers` (`all-MiniLM-L6-v2`, 384-d), `faiss-cpu` (`IndexFlatIP`), NumPy |
| Storage | SQLite (`candidates`, `candidate_embeddings`, `feedback`, `dataset_meta`) |
| Configuration and tuning | Root `config/*.yaml` (`scoring`, `jd`, `honeypot`, `logging`), PyYAML, Optuna |
| Explainability (optional) | Local Ollama (`qwen2.5:7b`) via `/api/generate_reasoning/{candidate_id}` |
| Observability | `prometheus-client`, `prometheus-fastapi-instrumentator` |
| Frontend | React 19, Vite 6, Oxlint |
| Testing & CI | pytest, GitHub Actions, Docker Compose |

## Getting Started

API startup never triggers automatic ingestion. Ingest either the `SAMPLE` fixture or your local `FULL` dataset explicitly first (see [docs/runbook.md](docs/runbook.md)):

```bash
# 1. Install editable package and dev dependencies
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

# 2. Explicitly ingest the 50-candidate sample fixture (or --mode FULL with data/raw/candidates.jsonl)
python -m backend.scripts.ingest --mode SAMPLE

# 3. Start the API
python -m backend.run                                  # http://127.0.0.1:8000, docs at /docs

# 4. Start the dashboard (new terminal)
npm --prefix frontend install
npm --prefix frontend run dev                          # http://localhost:5173
```

The first run downloads the embedding model if it is not cached. Full setup, environment variables, and the contribution workflow are in [docs/development.md](docs/development.md) and [docs/runbook.md](docs/runbook.md).

## Usage

```bash
# Ranked candidates with custom factor weights
curl "http://127.0.0.1:8000/api/candidates?limit=10&w_exp=0.2&w_skills=0.5&w_loc=0.15&w_beh=0.15"

# Rank against a custom role description
curl "http://127.0.0.1:8000/api/candidates?limit=10&jd_query=search+relevance+engineer+with+vector+databases"

# Pool statistics and top-100 CSV export
curl "http://127.0.0.1:8000/api/stats"
curl -o custom_submission.csv "http://127.0.0.1:8000/api/export"
```

The endpoint reference is in [docs/system_documentation.md](docs/system_documentation.md#9-rest-api).

## Evaluation Highlights

Measured on the 50 manually graded candidates in [`backend/eval/eval_set.json`](backend/eval/eval_set.json) (`Strong=2`, `Maybe=1`, `No=0`) with `python backend/eval/evaluate.py`:

| Metric | Lexical baseline | Hybrid |
| --- | --- | --- |
| `NDCG@10` | 0.9409 | **1.0000** |
| `Precision@10` (`Strong` + `Maybe`) | 0.60 | **0.70** |

Other recorded results:

- Synonym cosine similarity between 0.78 and 0.87 (target above 0.65); exact 100k-vector FAISS scoring in 7.20 ms and top-100 search in 17.09 ms.
- Optuna weight search (100 trials) reached `NDCG@10 = 1.0` on validation and held-out splits; the objective saturates on this small set, so the result does not discriminate between weightings.
- 100k-record API benchmark (before embeddings were added): warm `GET /api/candidates` p50 257 ms.
- 29 automated tests.

Methodology, caveats and full tables: [docs/system_documentation.md](docs/system_documentation.md#8-evaluation-methodology-and-results).

## Documentation

| Document | Contents |
| --- | --- |
| [docs/runbook.md](docs/runbook.md) | Local operations guide for `SAMPLE` vs. `FULL` dataset ingestion, configuration, and Docker |
| [docs/architecture.md](docs/architecture.md) | System components, data flow, storage model, design decisions and trade-offs, architectural principles |
| [docs/system_documentation.md](docs/system_documentation.md) | Scoring formulas, semantic retrieval, configuration, honeypot rules, Optuna optimization, evaluation, REST API, observability, benchmarks |
| [docs/development.md](docs/development.md) | Environment setup, running, testing, evaluation scripts, contribution workflow |
| [docs/roadmap.md](docs/roadmap.md) | Completed milestones (PRs #1, #3, #5, #11, #12), current limitations, planned enhancements |

## Project Status

Implemented through PR #12. Known limitations, including that optimized factor weights are not yet applied to live API defaults, are tracked in [docs/roadmap.md](docs/roadmap.md#2-current-limitations).
