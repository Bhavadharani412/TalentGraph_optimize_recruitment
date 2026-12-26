# Development Guide

Setup, daily workflows, testing, evaluation tooling and contribution conventions. For system design see [architecture.md](architecture.md); for algorithms, configuration keys and the API see [system_documentation.md](system_documentation.md).

## 1. Environment

| Requirement | Notes |
| --- | --- |
| Python | Developed and tested on 3.12 (code uses `X \| None` type syntax, so 3.10 or newer is required). |
| Node.js | Required by the Vite 6 / React 19 frontend (Node 18 or newer). Developed on Node 24. |
| Disk and network | The first run downloads `sentence-transformers/all-MiniLM-L6-v2` from the Hugging Face Hub if it is not cached; later runs are offline. |

### Backend dependencies

[`backend/requirements.txt`](../backend/requirements.txt) lists the runtime dependencies: FastAPI, Starlette, Uvicorn, Pydantic, PyYAML, pandas, NumPy, `prometheus-client`, `prometheus-fastapi-instrumentator`, `sentence-transformers`, `faiss-cpu` and `optuna`.

Test and benchmark tooling is not listed in that file and must be installed separately: `pytest`, `httpx` (used by FastAPI's `TestClient`) and `psutil` (used by `benchmark.py`).

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r backend/requirements.txt
pip install pytest httpx psutil
```

### Frontend dependencies

```bash
cd frontend
npm install
```

## 2. Repository layout

```text
TalentGraph_optimize_recruitment/
├── backend/
│   ├── app/
│   │   ├── config.py                  # Database path resolution, Pydantic scoring-config models and loader
│   │   └── main.py                    # FastAPI app, startup preload, REST routes
│   ├── config/scoring_config.yaml     # Scoring weights, thresholds, multipliers
│   ├── scoring/
│   │   ├── embeddings.py              # MiniLM encoder, domain expansion, FaissCandidateIndex
│   │   ├── features.py                # Feature extraction and penalties
│   │   ├── honeypot.py                # Consistency checks
│   │   ├── metrics.py                 # Prometheus metrics and /metrics access control
│   │   ├── normalization.py           # Weight normalization, bounded score combination
│   │   └── scoring.py                 # Eligibility gates, factor scores, hybrid score, reasoning
│   ├── eval/
│   │   ├── eval_set.json              # 50 labeled candidates (Strong / Maybe / No)
│   │   ├── evaluate.py                # Precision@10 and NDCG@10, lexical vs. hybrid
│   │   └── optimize_ranking.py        # Optuna weight optimization
│   ├── scripts/
│   │   ├── ingest.py                  # Batch ingestion into SQLite with embeddings
│   │   └── benchmark.py               # 100k-record ingestion and API benchmark
│   ├── tests/                         # pytest suite (see section 4)
│   ├── requirements.txt
│   └── run.py                         # Uvicorn entry point (127.0.0.1:8000, reload enabled)
├── frontend/                          # React 19 + Vite 6 dashboard (src/App.jsx, src/components/)
├── [PUB] India_runs_data_and_ai_challenge/   # Challenge data: sample_candidates.json, job_description.txt, candidate_schema.json
├── docs/                              # Project documentation
└── README.md
```

## 3. Running the system

### Ingest data

`ingest.py` reads `backend/database/candidates.jsonl`, falls back to the challenge directory's `candidates.jsonl`, and finally to `sample_candidates.json`. It writes `backend/database/candidates.db` (or the challenge directory database when that source is used).

```bash
cd backend
python scripts/ingest.py
```

Skipping this step is safe for the sample data: if the default database has no `candidates` table, the API seeds it from `sample_candidates.json` on startup. Re-run ingestion after changing `scoring_config.yaml` or the scoring code if you need `base_score` and `base_reasoning` to reflect the new values.

### Start the API

```bash
cd backend
python run.py
```

The API listens on `http://127.0.0.1:8000` (Swagger UI at `/docs`, metrics at `/metrics`). `run.py` starts Uvicorn with auto-reload. Restart the process after editing `scoring_config.yaml`; configuration is cached per process.

### Start the dashboard

```bash
cd frontend
npm run dev      # http://localhost:5173
npm run lint     # oxlint
npm run build    # production bundle
```

The dashboard calls the API at `http://127.0.0.1:8000` (hard-coded in `src/App.jsx`).

### Environment variables

| Variable | Default | Effect |
| --- | --- | --- |
| `CORS_ORIGINS` | `http://localhost:5173,http://127.0.0.1:5173` | Comma-separated CORS allowlist |
| `METRICS_API_KEY` | unset | Requires this token (`Authorization: Bearer` or `X-Metrics-Token`) on `/metrics` |
| `SCORING_CONFIG_PATH` | `backend/config/scoring_config.yaml` | Alternate scoring configuration file |
| `HF_HUB_OFFLINE`, `TRANSFORMERS_OFFLINE` | `1` (set by the encoder loader) | Offline-first model loading; reset to `0` automatically if the model is not cached |

Database resolution lives in `backend/app/config.py`: a pre-existing challenge-directory database is used when present, otherwise `backend/database/candidates.db`. Generated databases and `*.jsonl` files are git-ignored.

## 4. Testing

Run from the repository root:

```bash
pytest backend/tests -v
```

The suite contains 29 tests and takes roughly 25 to 50 seconds on a CPU-only machine; the semantic tests load the MiniLM model.

| File | Tests | Coverage |
| --- | --- | --- |
| `test_api.py` | 1 | CORS allowlist, `/api/stats`, `/api/candidates`, `/api/export` against a temporary database built from the sample data |
| `test_config.py` | 5 | Scoring output adapts to a modified YAML (hybrid weights, YOE bands, locations, penalties), defaults for empty files, missing-file error, validation failures |
| `test_eval_metrics.py` | 2 | Precision@K and NDCG@K arithmetic |
| `test_honeypot.py` | 7 | Positive cases and word-boundary false-positive regressions |
| `test_observability.py` | 2 | `/metrics` access control, counter accuracy over 1,000 requests |
| `test_optimize_ranking.py` | 3 | Disjoint deterministic split, weight normalization, SQLite study persistence |
| `test_scoring.py` | 5 | Keyword boundaries, tie prevention, single source of truth between ingestion and runtime |
| `test_semantic_matching.py` | 4 | Synonym cosine thresholds, 384-d BLOB round trip, hybrid NDCG gain (lexical `0.9409`, hybrid above `0.96`), 100k FAISS timing |

Notes:

- `test_config.py` and `test_optimize_ranking.py` reload the global scoring configuration; `test_config.py` restores the default after each test.
- `test_semantic_matching.py` asserts exact lexical `NDCG@10 == 0.9409`; changes to rule scoring will fail it deliberately.
- Tests depend on `sample_candidates.json` in the challenge directory.

## 5. Evaluation and benchmarking scripts

| Command | Purpose |
| --- | --- |
| `python backend/eval/evaluate.py` | Prints Precision@10, NDCG@10 and the top 10 for the lexical baseline and the hybrid ranker as JSON. |
| `python backend/eval/optimize_ranking.py --n-trials 100 --seed 42` | Runs the Optuna study and prints validation and held-out test metrics. Add `--update-config` to write the best weights to `scoring_config.yaml`. |
| `python backend/scripts/benchmark.py --count 100000 --warm-iters 20 --cold-iters 3` | Replicates the sample data to the requested size, ingests it, and reports ingestion time, cache load, RSS delta and API latency percentiles. |

Method details and recorded results are in [system_documentation.md](system_documentation.md#8-evaluation-methodology-and-results).

### Changing scoring behavior

1. Edit `backend/config/scoring_config.yaml` (values are validated on load; see [system_documentation.md](system_documentation.md#5-scoring-configuration)).
2. Run `pytest backend/tests` and `python backend/eval/evaluate.py` to compare against the recorded metrics.
3. Restart the API and, if stored baseline scores matter, re-run `scripts/ingest.py`.
4. For code changes to scoring, keep ingestion, API and evaluation on the shared `backend/scoring/` implementation; do not copy scoring logic elsewhere.

## 6. Contribution workflow

**Branches and commits**

- Create one branch per issue. Existing branches follow `feat/<topic>`, `feature/<topic>`, `refactor/<topic>` and `docs/<topic>`.
- Make small, self-contained commits with a conventional prefix (`feat`, `fix`, `refactor`, `test`, `docs`, `config`, `deps`), for example `config: add scoring_config.yaml with externalized scoring heuristics`.
- Keep dependency, implementation, test and documentation changes in separate commits where practical.

**Pull requests**

- Reference the issue (`Closes #N`), summarize the changes, and list the commands and results used for verification (test count, evaluation metrics).
- Update the relevant document when behavior, configuration keys, endpoints or benchmarks change. The history of merged work is summarized in [roadmap.md](roadmap.md#1-completed-milestones).

**Engineering conventions**

- **Single responsibility and no duplication.** Keep modules small and shared logic in `backend/scoring/`. Prefer pure functions for scoring helpers.
- **Validate early.** Add schema constraints to the Pydantic models in `app/config.py` for every new configuration key, and give it a documented default.
- **No magic numbers.** Weights, thresholds and multipliers belong in `scoring_config.yaml`, not in code.
- **Deterministic output.** Use stable tie-breakers, fixed seeds and no wall-clock dependence in scoring. Note that `features.py` uses a fixed reference date (`2026-06-28`) for activity recency.
- **Word-boundary matching.** Match keywords, company names and skills with word-boundary patterns; add a regression test for every false positive fixed.
- **Efficient data handling.** Process large inputs in batches, reuse persisted embeddings, and avoid unnecessary model calls.
- **Test what you change.** Add unit tests for new logic and edge cases; keep `pytest backend/tests` green before opening a PR.
- **Log explicitly.** Use `logging` with specific exception types instead of bare `except` blocks.
