# System Documentation

Technical reference for the implemented ranking pipeline: scoring methodology, semantic retrieval, configuration, weight optimization, evaluation, the REST API and observability. System structure and design rationale are in [architecture.md](architecture.md); setup, testing and contribution workflow are in [development.md](development.md); gaps and planned work are in [roadmap.md](roadmap.md).

## Contents

1. [Scoring pipeline](#1-scoring-pipeline)
2. [Rule-based factors](#2-rule-based-factors)
3. [Semantic embeddings and FAISS retrieval](#3-semantic-embeddings-and-faiss-retrieval)
4. [Hybrid combination](#4-hybrid-combination)
5. [Scoring configuration](#5-scoring-configuration)
6. [Honeypot detection](#6-honeypot-detection)
7. [Weight optimization with Optuna](#7-weight-optimization-with-optuna)
8. [Evaluation methodology and results](#8-evaluation-methodology-and-results)
9. [REST API](#9-rest-api)
10. [Observability](#10-observability)
11. [Performance benchmarks](#11-performance-benchmarks)

---

## 1. Scoring pipeline

`scoring.scoring.compute_dynamic_score()` is the single scoring entry point. `evaluate_candidate()` wraps it with honeypot detection, feature extraction and reasoning generation for raw candidate records.

```mermaid
flowchart TD
    A["Raw candidate"] --> B{"is_honeypot()"}
    B -- "flagged" --> X1["Excluded"]
    B -- "clean" --> C["extract_candidate_features()"]
    C --> D{"all_service?"}
    D -- "consulting-only history" --> X2["Excluded"]
    D -- "no" --> E{"location score greater than min_location_score?"}
    E -- "no" --> X3["Excluded"]
    E -- "yes" --> F{"lexical core or semantic core?"}
    F -- "neither" --> X4["Excluded"]
    F -- "yes" --> G["Factor scores: YOE, skills, location, behavioral + bonus"]
    G --> H["Rule score (bounded)"]
    H --> I["Hybrid with calibrated semantic score"]
    I --> J["Multiply by penalty product"]
    J --> K["Final score in 0..1"]
```

A candidate is ineligible (`None` is returned and the candidate is omitted from rankings) when any gate fails:

| Gate | Condition |
| --- | --- |
| Honeypot | Any check in [section 6](#6-honeypot-detection) fires. |
| Consulting-only | Every employer matches `SERVICES_COMPANIES` (Infosys, Wipro, TCS, Accenture, ...) using word-boundary matching. |
| Location | Location score is at or below `location.min_location_score` (outside India and unwilling to relocate). |
| Core skills | No lexical core (`has_embeddings`, `has_vector_db` or `has_eval`) and no semantic core. The semantic core requires `has_semantic_ml_equiv`, an engineering-style title, and a semantic score of at least `hybrid.semantic_qualification_threshold` (or no semantic score). |

## 2. Rule-based factors

Four factor scores in `[0, 1]` are combined with normalized weights $w_{exp}, w_{skills}, w_{loc}, w_{beh}$ (non-negative, rescaled to sum to 1; an all-zero vector falls back to the configured factor weights).

$$S_{rule}=\frac{\min\!\big(1,\;w_{exp}S_{yoe}+w_{skills}S_{skills}+w_{loc}S_{loc}+w_{beh}S_{beh}\big)+\min(B,\,B_{max})}{1+B_{max}}$$

Dividing by $1+B_{max}$ keeps $S_{rule}\in[0,1]$ without clipping, which prevents top candidates from tying at `1.0` (PR #1).

**Experience** (`yoe.*`): a step function over years of experience.

| Range | Score |
| --- | --- |
| 6.0 to 8.5 | 1.0 |
| 5.0 to <6.0 or >8.5 to 9.5 | 0.8 |
| 4.0 to <5.0 or >9.5 to 11.0 | 0.5 |
| Otherwise | 0.1 |

**Skills** (`skills.*`): additive, maximum 1.0.

| Signal | Contribution |
| --- | --- |
| Embeddings skill (`sentence transformers`, `embeddings`, `semantic search`, `vector search`, `vector representations`) | +0.25 |
| Semantic-core fallback, only when the embeddings skill is absent | +0.20 |
| Vector database skill (`pinecone`, `faiss`, `weaviate`, `milvus`, `qdrant`, `pgvector`, `elasticsearch`, `opensearch`) | +0.25 |
| `python` | +0.15 |
| Evaluation keyword in profile text (`ndcg`, `mrr`, `map`, `a/b test`, `offline evaluation`, `evaluation framework`; word-boundary matched) | +0.20 |
| Nice-to-have matches (`lora`, `qlora`, `peft`, `xgboost`, `learning-to-rank`, `distributed systems`, `inference optimization`) | +0.05 each, capped at +0.15 |

**Location** (`location.*`): substring match on `"<location>, <country>"`.

| Condition | Relocating | Not relocating |
| --- | --- | --- |
| Preferred city (`pune`, `noida`, `delhi`, `ncr`, `hyderabad`, `mumbai`, `gurgaon`, `ghaziabad`, `faridabad`) | 1.0 | 1.0 |
| Tier-1 city (`bangalore`, `chennai`, `kolkata`) | 0.9 | 0.7 |
| Elsewhere in India | 0.7 | 0.4 |
| Outside India | 0.2 | 0.05 |

**Behavioral** (`behavioral.*`): the product of three multipliers, $S_{beh}=M_{notice}\cdot M_{activity}\cdot M_{response}$.

| Multiplier | Tiers |
| --- | --- |
| Notice period (days) | ≤30: 1.0, ≤45: 0.9, ≤60: 0.8, ≤90: 0.6, otherwise 0.4 |
| Days since last active | missing: 0.5, ≤30: 1.0, ≤90: 0.8, ≤180: 0.6, otherwise 0.2 |
| Recruiter response rate | ≥0.6: 1.0, ≥0.3: 0.8, otherwise 0.5 |

**Bonus** (`bonuses.*`): `open_to_work_flag` (+0.05), `github_activity_score` above 40 (+0.05), `saved_by_recruiters_30d` above 2 (+0.05), capped at `max_bonus = 0.15`.

**Career penalties** (`penalties.*`), computed in `features.py` and multiplied into the final score:

| Penalty | Trigger | Multiplier |
| --- | --- | --- |
| Title chaser | At least 3 roles with average tenure below 18 months | 0.7 |
| CV/speech bias | CV or speech skills without NLP, IR, embeddings or vector DB skills | 0.5 |
| LangChain-only | `langchain` or `rag` without classical ML skills or text evidence | 0.5 |
| Pure researcher | Title contains researcher, scientist, academic or postdoc and no engineer, developer, lead or manager | 0.5 |

## 3. Semantic embeddings and FAISS retrieval

Implemented in `backend/scoring/embeddings.py` (PR #5, issue #4).

```mermaid
flowchart LR
    C["Candidate record"] --> T["build_candidate_text()"]
    T --> E["enrich_technical_text()"]
    E --> M["all-MiniLM-L6-v2"]
    M --> V["384-d L2-normalized float32"]
    V --> B[("candidate_embeddings BLOB, 1,536 bytes")]
    B --> F["FaissCandidateIndex (IndexFlatIP)"]
    Q["JD query text"] --> M
    M --> QV["Query vector"]
    QV --> F
    F --> S["Cosine similarity per candidate"]
```

- **Text**: `Title: <current title>. Past roles: <titles>. Skills: <skill names>.` followed, when keywords match, by `Domain concepts: ...`. Free-text summaries and job descriptions are not embedded.
- **Domain expansion**: seven word-boundary regex groups (frontend, deep learning, vector databases, retrieval and recommendation, LLM fine-tuning, ranking evaluation, MLOps) append canonical phrases so that terse skill lists land near their domain in embedding space.
- **Model**: `sentence-transformers/all-MiniLM-L6-v2`, loaded offline-first and cached for the process. Batch embeddings are additionally memoized by text.
- **Index**: `FaissCandidateIndex` wraps `faiss.IndexFlatIP(384)`. Vectors are L2-normalized, so the inner product is the exact cosine similarity. `score_all()` computes similarities for the whole pool as a matrix-vector product clipped to `[0, 1]`; `search_top_k()` uses `index.search`.
- **Default query**: `DEFAULT_JD_QUERY` describes the Senior AI Engineer role. `GET /api/candidates` accepts `jd_query` to embed and score against a custom query.

## 4. Hybrid combination

When a semantic score $S_{sem}$ is available, it is calibrated by the rule score and blended with it, using $\alpha=$ `hybrid.semantic_weight`:

$$\tilde S_{sem}=\min\!\big(1,\;S_{sem}\,(c_0+c_1\,S_{rule})\big),\qquad c_0=0.4,\; c_1=0.9$$

$$S_{final}=\big(\alpha\,\tilde S_{sem}+(1-\alpha)\,S_{rule}\big)\cdot P_{tenure}P_{cv}P_{langchain}P_{research}$$

Without a semantic score, $S_{final}=S_{rule}\cdot\prod P$. The product of penalties is clamped to `[0, 1]`. Results are ordered by `(-round(score, 4), candidate_id)`, so ties are broken deterministically.

`hybrid.rule_weight` is validated to satisfy `semantic_weight + rule_weight = 1` but the scorer uses `1 - semantic_weight`.

## 5. Scoring configuration

All parameters in sections 2 to 4 are defined in [`backend/config/scoring_config.yaml`](../backend/config/scoring_config.yaml) and validated by the Pydantic models in [`backend/app/config.py`](../backend/app/config.py) (PR #11, issue #6).

**Sections**

| Section | Keys |
| --- | --- |
| `hybrid` | `semantic_weight`, `rule_weight`, `semantic_qualification_threshold`, `calibration_base`, `calibration_scale` |
| `factor_weights` | `experience`, `skills`, `location`, `behavioral` |
| `bonuses` | `max_bonus`, `open_to_work`, `github_activity_threshold`, `github_activity`, `saved_by_recruiters_threshold`, `saved_by_recruiters` |
| `yoe` | `ideal_min/max/score`, `near_min/max/score`, `acceptable_min/max/score`, `fallback_score` |
| `location` | `preferred_cities`, `tier1_extra_cities`, the eight score keys, `min_location_score` |
| `skills` | `embeddings_score`, `semantic_core_fallback_score`, `vector_db_score`, `python_score`, `eval_score`, `nice_to_have_per_match`, `nice_to_have_max` |
| `behavioral` | `notice_period_tiers`, `days_since_active_tiers`, `recruiter_response_tiers` and their fallback multipliers |
| `penalties` | `title_chaser_min_jobs`, `title_chaser_max_avg_months`, `title_chaser_multiplier`, `cv_speech_multiplier`, `langchain_multiplier`, `research_multiplier` |

**Loading and defaults**

- `get_scoring_config()` loads and caches the configuration on first use; `reload_scoring_config(path)` replaces the cache (used by tests).
- The path is resolved from the `config_path` argument, then the `SCORING_CONFIG_PATH` environment variable, then `backend/config/scoring_config.yaml`.
- Omitted sections or keys take the model defaults, which are the original heuristic values (`semantic_weight 0.60`, `rule_weight 0.40`, factor weights `0.25 / 0.45 / 0.15 / 0.15`). An empty file yields all defaults. A missing default file logs a warning and uses defaults; a missing explicitly supplied path raises `FileNotFoundError`.
- The shipped YAML overrides the hybrid and factor weights with the values produced by the optimization in [section 7](#7-weight-optimization-with-optuna).

**Validation** (failures raise `pydantic.ValidationError` at load time)

- Probabilities and multipliers are bounded to `[0, 1]`; factor weights are non-negative with at least one positive.
- `semantic_weight + rule_weight` must equal 1.0 (tolerance `1e-6`).
- YOE boundaries must satisfy `acceptable_min <= near_min <= ideal_min <= ideal_max <= near_max <= acceptable_max`.
- Tier lists are typed (`max_days`, `min_rate`, `multiplier`) and sorted at use time.

**Operational behavior**

- The configuration is read once per process. Restart the API after editing the file.
- Penalty multipliers are applied while extracting features, so they take effect when the cache is rebuilt at startup.
- `base_score` and `base_reasoning` stored by ingestion reflect the configuration at ingestion time; re-run `ingest.py` to refresh them.
- `GET /api/candidates` and `GET /api/export` pass explicit factor weights (query defaults `0.25 / 0.45 / 0.15 / 0.15`) into the scorer, and the dashboard sliders start from the same values. The YAML `factor_weights` therefore govern `evaluate_candidate()`, ingestion and evaluation, while every other YAML parameter, including `semantic_weight`, also applies to the API. See [roadmap.md](roadmap.md#2-current-limitations).

## 6. Honeypot detection

`backend/scoring/honeypot.py` flags records that are internally inconsistent. All text matching uses precompiled word-boundary patterns with substring pre-filters.

| # | Check | Condition |
| --- | --- | --- |
| 1 | Zero-duration expert skills | At least 3 skills rated `expert` or `advanced` with `duration_months = 0` |
| 2 | Skill duration vs. experience | A skill's duration exceeds `years_of_experience * 12 + 24` months |
| 3 | Job dates vs. duration | `duration_months` differs from the start/end date span by more than 12 months |
| 4 | Total experience mismatch | Career-history total differs from `years_of_experience` by more than 3.0 years |
| 5 | Title/description contradiction | `DevOps` title with a `React` description lacking infrastructure terms; `Mobile` title with a QA-only description |
| 6 | Pre-foundation employment | Start year precedes the founding year of a known startup (26 entries in `FOUNDATION_YEARS`) |

Word-boundary matching prevents false positives such as `ola` in `Motorola Solutions` and `cred` in `Credit Suisse`. Each flag increments `talentgraph_honeypot_flags_total{source="detector"}`.

## 7. Weight optimization with Optuna

`backend/eval/optimize_ranking.py` tunes the factor weights and the hybrid blend against `NDCG@10` (PR #12, issue #7).

**Search space**

| Parameter | Range | Handling |
| --- | --- | --- |
| `raw_w_exp`, `raw_w_skills`, `raw_w_loc`, `raw_w_beh` | `[0.05, 1.0]` | Divided by their sum with `normalize_weights()` so the four factor weights sum to 1 |
| `semantic_weight` | `[0.0, 1.0]` | `rule_weight = 1 - semantic_weight` |

**Procedure**

1. Load the 50 labeled candidates from `eval_set.json` and `sample_candidates.json`.
2. Split deterministically by label (`stratified_split`, `val_ratio=0.6`, `seed=42`): 31 validation and 19 held-out test candidates. A label with a single member (the only `Strong` candidate) is placed in the validation split.
3. Precompute honeypot status, features and semantic scores once per split, so each trial only re-evaluates weights.
4. Run a TPE study (`TPESampler(seed=seed)`, direction `maximize`) whose objective is `NDCG@10` on the validation split only.
5. Evaluate the best parameters once on the held-out test split and print both metric sets as JSON.
6. With `--update-config`, write the best weights into `scoring_config.yaml`.

Trials are stored in a SQLite study (`backend/eval/optuna_study.db`, study `talentgraph-ltr-weights`, `load_if_exists=True`). The `*.db` pattern is git-ignored, so the study file is not versioned, and re-running with the same study name appends trials to the existing study.

**Reproduce**

```bash
python backend/eval/optimize_ranking.py --n-trials 100 --seed 42
python backend/eval/optimize_ranking.py --n-trials 100 --seed 42 --update-config
```

Options: `--n-trials`, `--val-ratio`, `--seed`, `--storage`, `--study-name`, `--update-config`. `--update-config` rewrites the YAML with `yaml.safe_dump`, which normalizes formatting and drops comments; review the diff before committing.

**Result (100 trials, seed 42)**

| Parameter | Heuristic | Optimized (shipped) |
| --- | --- | --- |
| `semantic_weight` | 0.60 | 0.156 |
| `rule_weight` | 0.40 | 0.844 |
| experience | 0.25 | 0.149 |
| skills | 0.45 | 0.350 |
| location | 0.15 | 0.2737 |
| behavioral | 0.15 | 0.2272 |

| Split | Candidates | Candidates returned by the scorer | NDCG@10 |
| --- | --- | --- | --- |
| Validation | 31 | 5 | 1.0000 |
| Held-out test | 19 | 2 | 1.0000 |

**Interpretation.** The best trial was number 0: the objective reached its maximum immediately, so many weight settings tie at `1.0` and the reported optimum is the first one found rather than a unique maximizer. With 7 eligible candidates in the pool and only one `Strong` label, `NDCG@10` saturates and cannot rank competing weightings. The shipped weights are therefore a valid maximizer, not evidence that they are better than the heuristic values. See [roadmap.md](roadmap.md#2-current-limitations).

## 8. Evaluation methodology and results

`backend/eval/evaluate.py` scores the 50 candidates in `sample_candidates.json`, graded against `job_description.txt` in `backend/eval/eval_set.json`: 1 `Strong` (gain 2), 6 `Maybe` (gain 1), 43 `No` (gain 0).

- **Ranking**: eligible candidates sorted by `(-round(score, 6), candidate_id)`.
- **Precision@10**: share of the top 10 slots filled by candidates with grade at or above the threshold. The denominator is always 10, so 7 eligible candidates yield at most `0.70`.
- **NDCG@10**: $DCG=\sum_i \frac{2^{rel_i}-1}{\log_2(i+1)}$ normalized by the ideal DCG over all labels.
- **Lexical baseline**: rule score only (`semantic_score=None`, `has_semantic_ml_equiv=False`).
- **Hybrid**: rule score blended with cosine similarity to `DEFAULT_JD_QUERY` using the configured `semantic_weight`.

| Metric | Lexical baseline | Hybrid |
| --- | --- | --- |
| Candidates returned | 6 | 7 |
| Precision@10 (`Strong` + `Maybe`) | 0.60 | 0.70 |
| Precision@10 (`Strong` only) | 0.10 | 0.10 |
| NDCG@10 | 0.9409 | 1.0000 |

The hybrid ranker recovers `CAND_0000035` (a Hyderabad full-stack developer with recommendation-systems experience and no literal retrieval keywords), which the lexical baseline excludes. These figures were reproduced after the PR #12 weights were applied (`python backend/eval/evaluate.py`). Caveats: the set contains 50 candidates and one `Strong` label, the labels were assigned manually by the project team, and the weights in [section 7](#7-weight-optimization-with-optuna) were tuned on a subset of the same pool. The `mode` string printed by `evaluate.py` (`hybrid_semantic_60_40`) is a fixed label and does not reflect the configured weights.

## 9. REST API

Base URL `http://127.0.0.1:8000`, interactive schema at `/docs`.

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/` | Service name, version (`1.2.0`), loaded candidate count, endpoint list |
| `GET` | `/api/stats` | Pool statistics: `total`, `valid`, `honeypots`, `avg_yoe`, `avg_notice`, `top_locations` |
| `GET` | `/api/candidates` | Filtered, scored and paginated ranking |
| `GET` | `/api/candidates/{candidate_id}` | Full stored profile (`404` if unknown) |
| `GET` | `/api/feedback` | Map of `candidate_id` to `{rating, notes}` |
| `POST` | `/api/feedback` | Upsert `{candidate_id, rating, notes}` |
| `GET` | `/api/export` | Top 100 as CSV `custom_submission.csv` (`candidate_id,rank,score,reasoning`) |
| `GET` | `/metrics` | Prometheus scrape, access-controlled |

**`GET /api/candidates` parameters**

| Parameter | Default | Meaning |
| --- | --- | --- |
| `page`, `limit` | `1`, `50` | Pagination |
| `search` | `""` | Substring over name, headline, title and company |
| `min_yoe`, `max_yoe` | `0.0`, `50.0` | Experience range |
| `max_notice` | `180` | Maximum notice period in days |
| `skill` | none | Exact skill name (lower-cased) |
| `location_pref` | none | Substring of `"<location>, <country>"` |
| `jd_query` | none | Free-text query embedded and scored against all candidates instead of `DEFAULT_JD_QUERY` |
| `include_honeypots` | `false` | Include flagged profiles with score `0.0` |
| `w_exp`, `w_skills`, `w_loc`, `w_beh` | `0.25`, `0.45`, `0.15`, `0.15` | Factor weights, normalized server-side |

Response:

```json
{
  "total": 7,
  "page": 1,
  "limit": 50,
  "candidates": [
    {
      "candidate_id": "CAND_0000031",
      "name": "...",
      "headline": "...",
      "years_of_experience": 6.0,
      "location": "...",
      "current_company": "...",
      "current_title": "...",
      "notice_period_days": 30,
      "score": 0.5638,
      "semantic_score": 0.58,
      "reasoning": "Candidate is a current ... specializing in ...",
      "is_honeypot": 0,
      "honeypot_reason": null
    }
  ]
}
```

Ineligible candidates are omitted, so `total` is the number of eligible matches. If the cache is empty the endpoint attempts to reload it. `GET /api/export` ignores filters and honeypots and accepts only the four weight parameters.

## 10. Observability

`setup_observability()` in `backend/scoring/metrics.py` adds `prometheus-fastapi-instrumentator` (when installed), request middleware and a `/metrics` route (PR #3, issue #2).

| Metric | Type | Labels | Meaning |
| --- | --- | --- | --- |
| `http_requests_total` | Counter | `method`, `handler`, `status` | Request volume and error rate |
| `http_request_duration_seconds` | Histogram | `method`, `handler` | Latency (buckets 1 ms to 10 s) |
| `talentgraph_cache_hits_total` | Counter | `endpoint` | Cache hits on `/api/candidates`, `/api/stats`, `/api/export` |
| `talentgraph_cache_misses_total` | Counter | `endpoint` | Requests that found an empty cache |
| `talentgraph_honeypot_flags_total` | Counter | `source` | `detector` (ingestion and evaluation) or `api_filter` (request-time) |
| `talentgraph_candidates_scored_total` | Counter | none | Candidates scored by the API |
| `talentgraph_cache_candidates_loaded` | Gauge | none | Records in the cache |

**Access control.** Without `METRICS_API_KEY`, scrapes are allowed from `127.0.0.1`, `::1`, `localhost` and RFC1918 addresses, using the first `X-Forwarded-For` entry when present. With `METRICS_API_KEY` set, requests must send `Authorization: Bearer <key>` or `X-Metrics-Token`; the IP allowlist is then not consulted. Other callers receive `403`.

**Validation.** `backend/tests/test_observability.py` checks access control and counter accuracy over 1,000 requests (500 to `/api/candidates`, 500 to `/api/stats`), which completed in 4.580 s (4.58 ms per request end to end, including the test client).

## 11. Performance benchmarks

### Semantic retrieval (`backend/tests/test_semantic_matching.py`, PR #5)

| Benchmark | Result | Target |
| --- | --- | --- |
| Cosine: `Frontend` vs. `React, Vue` | 0.7818 | > 0.65 |
| Cosine: `Deep Learning frameworks` vs. `PyTorch, TensorFlow` | 0.8664 | > 0.65 |
| Cosine: `Vector database retrieval` vs. `FAISS, Pinecone, Milvus` | 0.8425 | > 0.65 |
| Uncached encoding | 30.52 ms per candidate | CPU, batch of 32 |
| 100k `IndexFlatIP(384)` build | 114.97 ms | 100,000 × 384 `float32` |
| 100k top-100 search | 17.09 ms | test asserts < 250 ms |
| 100k full-pool cosine scoring | 7.20 ms | vectorized |

The 100k index is the 50 sample embeddings tiled 2,000 times, so these timings characterize index size, not data diversity.

### End-to-end API at 100,000 records (`backend/scripts/benchmark.py`, PR #1)

| Metric | Before PR #1 | After PR #1 |
| --- | --- | --- |
| Ingestion | 32.24 s | 61.69 s |
| Cache load | 13.01 s | 32.98 s |
| Cache RAM delta | 226.64 MB | 249.75 MB |
| Cold API p50 / p95 | 13,736.09 / 14,655.74 ms | 33,083.77 / 34,305.36 ms |
| Warm `GET /api/candidates` p50 / p95 | 309.13 / 320.04 ms | 257.20 / 270.00 ms |
| Re-rank p50 / p95 | 294.97 / 311.13 ms | 248.59 / 258.10 ms |

Method: `python backend/scripts/benchmark.py --count 100000 --warm-iters 20 --cold-iters 3` replicates `sample_candidates.json` into a temporary 100,000-line JSONL file, ingests it into a temporary SQLite database, measures process RSS with `psutil`, and times `/api/candidates?page=1&limit=50` through `TestClient`. These measurements predate the embedding, FAISS and configuration changes and have not been repeated; the additional 100,000 × 384 `float32` matrix alone is about 154 MB. The cold-start regression from PR #1 (extra feature precomputation) was documented at the time and is not resolved.
