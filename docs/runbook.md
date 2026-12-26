# Local Operations Runbook

This runbook explains how to configure, ingest, and run TalentGraph AI locally in both **SAMPLE** (50-candidate development fixture) and **FULL** (full candidate JSONL dataset) modes.

## 1. Prerequisites

- Python 3.10+ (tested on 3.12)
- Node.js 18+ (for the React dashboard)
- Optional: local Ollama with `qwen2.5:7b` for `/api/generate_reasoning/{candidate_id}`

Install the package in editable mode from the repository root:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"
npm --prefix frontend install
```

Copy `.env.example` to `.env` and adjust any overrides:

```bash
cp .env.example .env
```

## 2. Dataset Modes (`SAMPLE` vs. `FULL`)

TalentGraph AI enforces explicit dataset provenance and **never silently falls back** to the 50-candidate sample fixture when `FULL` mode is requested.

| Mode | Default Input Path | Behavior When Missing |
| --- | --- | --- |
| `SAMPLE` | `data/external/sample_candidates.json` | Fails with `FileNotFoundError` |
| `FULL` | `data/raw/candidates.jsonl` | Fails with `FileNotFoundError` (never falls back to `SAMPLE`) |

All ingestion runs write provenance metadata (`dataset_mode`, `is_sample`, `source_path`, `candidate_count`, `honeypot_count`, `ingested_at`) into the SQLite `dataset_meta` table, which is surfaced by `GET /api/stats` and displayed at the top of the dashboard.

## 3. Running with the Sample Dataset (50 Candidates)

1. Explicitly ingest the sample fixture into `data/processed/candidates.db`:

   ```bash
   python -m backend.scripts.ingest --mode SAMPLE
   ```

2. Start the FastAPI server (startup loads the existing SQLite database and **never** auto-ingests):

   ```bash
   python -m backend.run
   ```

3. Start the React dashboard:

   ```bash
   npm --prefix frontend run dev
   ```

4. Verify provenance via `GET /api/stats`:

   ```bash
   curl http://127.0.0.1:8000/api/stats
   ```

   Expect `"dataset_mode": "SAMPLE"`, `"is_sample": true`, and `"candidate_count": 50`. The dashboard displays an amber `SAMPLE DATASET (SAMPLE)` banner.

## 4. Running with the Full Dataset (Local Only)

Large datasets are excluded from version control (`data/raw/` and `data/processed/` are git-ignored).

1. Place your full JSONL dataset at `data/raw/candidates.jsonl` (or set `RAW_DATA_PATH=/absolute/path/to/candidates.jsonl` in `.env`).
2. Set `DATASET_MODE=FULL` in `.env` (or pass `--mode FULL` directly).
3. Run explicit ingestion:

   ```bash
   python -m backend.scripts.ingest --mode FULL
   ```

   To ingest without precomputing 384-d embeddings (faster, embeddings will be computed on startup if needed):

   ```bash
   python -m backend.scripts.ingest --mode FULL --skip-embeddings
   ```

4. Start the API and verify `GET /api/stats` reports `"dataset_mode": "FULL"`, `"is_sample": false`, and the exact ingested `candidate_count`.

> **Note:** Full 100,000-candidate ingestion and API latency must be validated locally against your actual `data/raw/candidates.jsonl` file; automated CI only runs against the 50-candidate fixture in `data/external/sample_candidates.json`.

## 5. Tuning Configuration

All tunable heuristics live under root `config/`:

- `config/scoring.yaml`: hybrid weights, 4-factor weights, YOE boundaries, location multipliers, bonuses, behavioral tiers, penalties, and `ref_date`.
- `config/jd.yaml`: default JD query, embedding model name/dimension, skill taxonomies, consulting company list, and domain expansion patterns.
- `config/honeypot.yaml`: startup foundation years and career-consistency thresholds.
- `config/logging.yaml`: Python `logging.config.dictConfig` specification.

Restart the API after editing YAML files. Re-run ingestion if you want stored `base_score` and `base_reasoning` columns refreshed.

## 6. Docker Compose

```bash
# Ingest first so data/processed/candidates.db exists
python -m backend.scripts.ingest --mode SAMPLE
docker compose up --build
```
