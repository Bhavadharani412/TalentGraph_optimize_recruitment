# TalentGraph AI — Technical Architecture & System Documentation

TalentGraph AI is a high-performance recruiting co-pilot and automated candidate scoring engine designed to identify, rank, and audit candidate suitability for specialized technological roles. This document describes the system architecture, algorithmic scoring rules, data structures, caching mechanics, and front-end interface guidelines of the platform.

---

## 1. System Design & Component Architecture

TalentGraph AI is built using a modern decoupled client-server architecture designed for high throughput, CPU-efficiency, and minimal latency when processing large datasets.

```mermaid
graph TB
    subgraph Data Layer
        Source[candidates.jsonl]
        DB[(SQLite database)]
        Cache[(RAM Metadata Cache)]
    end
    
    subgraph Service Layer
        API[FastAPI Server]
        Scorer[Dynamic Ranking Engine]
        Auditor[Honeypot Integrity Check]
    end
    
    subgraph Client Layer
        SPA[React / Vite Dashboard]
        CSS[Vanilla CSS / Glassmorphism]
    end

    Source -->|Batch Ingest| DB
    DB -->|Startup Preload| Cache
    Cache -->|Quick Search/Filter| Scorer
    Scorer -->|Custom Weights| API
    API -->|REST / JSON| SPA
    SPA -->|Tuning & Export| API
```

### Components
1. **Data Ingestion (`ingest.py`)**: Runs offline to convert raw semi-structured JSONL records into a structured SQLite schema. During ingestion, it executes deterministic honeypot profiling and precalculates baseline match reasonings.
2. **Backend API (`server.py` / `main.py`)**: Exposes REST endpoints via FastAPI. On startup, it pre-processes the database records into an in-memory cached index structure to eliminate runtime database serialization overhead.
3. **Frontend Client (React/Vite)**: Rendered dynamically in modern browsers using custom CSS grids, flexboxes, and transition layers, supporting zero-latency sliders, timeline mapping, and CSV exports.

---

## 2. In-Memory Caching & Performance Architecture

A primary requirement of the system is the ability to search, filter, and re-rank a pool of **100,000 candidates** on demand within a single web request. 

### Database Schema
The SQLite database stores the candidate details in a hybrid document-relational structure:
* **Relational Columns**: Indexable columns like `years_of_experience`, `location`, `notice_period_days`, and `is_honeypot` are extracted to allow fast relational filters.
* **Document Column**: The complete candidate profile is stored as a zipped `raw_json` string inside a `TEXT` column, eliminating complex relational joins when retrieving the candidate's full timeline or capability matrix.

### Memory Caching & Query Execution
During the FastAPI application startup phase, the cache is populated:
1. All records are loaded into memory:
   ```sql
   SELECT candidate_id, is_honeypot, honeypot_reason, base_score, base_reasoning, raw_json 
   FROM candidates
   ```
2. The `raw_json` is parsed once.
3. Word-boundary regex and keyword-matching operations (such as scanning for evaluation keywords, CV/Speech indicators, or nice-to-have skills) are processed ahead of time via `scoring/features.py`.
4. Precomputed boolean markers (e.g., `has_embeddings`, `has_vector_db`, `has_python`, `all_service`) are saved as a lightweight Python dictionary.

> [!NOTE]
> Because `/api/candidates` filters and scores records from the in-memory cache rather than issuing per-request SQL queries, the SQLite indexes (`idx_yoe`, `idx_score`, `idx_honeypot`, `idx_notice`, `idx_location`) are only used by direct SQLite queries. See `backend/scripts/benchmark.py` for reproducible RAM and latency measurements on your target hardware.

---

## 3. Rule-Based Candidate Scoring Engine

The candidate ranking score is a **rule-based, exact-name and keyword** multi-factor weighted equation (not semantic/embedding retrieval).

$$Score = \frac{(Score_{YoE} \times w_{YoE}) + (Score_{Skills} \times w_{Skills}) + (Score_{Loc} \times w_{Loc}) + (Score_{Beh} \times w_{Beh}) + Bonus}{1.0 + Bonus_{max}} \times Penalties$$

The factor weights are normalized to sum to $1.0$, and dividing by $1.0 + Bonus_{max}$ ($1.15$) keeps the score strictly within $[0.0, 1.0]$ without hard-clipping ties at $1.0$.

### 3.1 Experience Scoring ($Score_{YoE}$)
Experience scoring is parameterized as a step function around the target range (5–9 years):
* **6.0 to 8.5 Years**: $1.0$ (Ideal)
* **5.0 to 6.0 / 8.5 to 9.5 Years**: $0.8$ (Strong match)
* **4.0 to 5.0 / 9.5 to 11.0 Years**: $0.5$ (Qualified)
* **Under 4.0 / Over 11.0 Years**: $0.1$ (Outside target profile)

### 3.2 Skill Matching Score ($Score_{Skills}$)
Skills scoring validates the combination of required foundational skills and supplementary qualifications:
* **Dense Embeddings** (e.g., `sentence-transformers`, `semantic search`): $+0.25$
* **Vector Databases** (e.g., `pinecone`, `weaviate`, `faiss`): $+0.25$
* **Python Language Proficiency**: $+0.15$
* **Evaluation Frameworks** (e.g., `ndcg`, `mrr`, `a/b tests`): $+0.20$
* **Nice-to-Haves** (e.g., `lora`, `xgboost`, `distributed systems`): $+0.05$ per match (up to $+0.15$ maximum)

*If a candidate has no embeddings, vector DB, or evaluation experience, they are excluded from the ranking ($Score = None$).*

### 3.3 Location & Relocation Scoring ($Score_{Loc}$)
Scoring prioritizes hybrid offices in Noida/Pune and candidates willing to relocate:
* **Noida / Pune (and NCR, Mumbai, Hyderabad, Gurgaon)**: $1.0$
* **Tier-1 Indian Cities** (Bangalore, Chennai, Kolkata): $0.9$ if willing to relocate, $0.7$ otherwise.
* **Other Locations (India)**: $0.7$ if willing to relocate, $0.4$ otherwise.
* **Outside India**: $0.2$ if willing to relocate, $0.05$ otherwise.

*Candidates outside India who are unwilling to relocate ($Score_{Loc} \le 0.1$) are excluded from the ranking.*

### 3.4 Behavioral & Availability Score ($Score_{Beh}$)
Computed as the product of three distinct platform indicators:

$$Score_{Beh} = Mult_{Notice} \times Mult_{Activity} \times Mult_{Response}$$

* **Notice Period Multiplier ($Mult_{Notice}$)**: 
  * $\le 30$ days: $1.0$ | $\le 45$ days: $0.9$ | $\le 60$ days: $0.8$ | $\le 90$ days: $0.6$ | $> 90$ days: $0.4$
* **Activity Recency Multiplier ($Mult_{Activity}$)**:
  * $\le 30$ days: $1.0$ | $\le 90$ days: $0.8$ | $\le 180$ days: $0.6$ | $> 180$ days: $0.2$
* **Recruiter Response Rate ($Mult_{Response}$)**:
  * $\ge 60\%$: $1.0$ | $\ge 30\%$: $0.8$ | $< 30\%$: $0.5$

### 3.5 Penalties & Exclusions
To counter keyword-stuffing and ensure production experience, the system applies four modifiers:
1. **Title-Chaser Penalty ($\times 0.7$)**: Triggered if a candidate averages less than 18 months per role across three or more jobs (indicating short tenure behavior).
2. **Services-Only Exclusion (Discard)**: Discards candidates who have only worked at massive consulting/outsourcing companies (e.g., Infosys, Wipro, TCS, Accenture) without product company experience.
3. **Computer Vision/Speech Bias Penalty ($\times 0.5$)**: Applied if a candidate has CV or speech skills without foundational NLP, search, or retrieval experience.
4. **LangChain-Only Penalty ($\times 0.5$)**: Applied if the profile relies on recent LangChain/RAG tools without historical machine learning framework experience (PyTorch, TensorFlow, Scikit-learn).
5. **Pure Researcher Penalty ($\times 0.5$)**: Applied if the current title is purely academic (e.g., Scientist, Postdoc) without software engineering tags.

---

## 4. Profile Integrity & Honeypot Auditing

The system runs a series of diagnostic integrity checks to flag **honeypot** accounts containing subtly impossible career histories:

| Diagnostic Check | Condition | Logic |
| :--- | :--- | :--- |
| **Zero-Duration Skill Trap** | High proficiency in skills with no usage duration | Flags candidate if $\ge 3$ advanced/expert skills list `duration_months = 0`. |
| **Skill Duration Mismatch** | Skill usage exceeds professional experience | Flags candidate if any skill's duration exceeds the profile's `years_of_experience` by more than 24 months. |
| **Career Timeline Mismatch** | Calendar start/end dates mismatch duration | Flags candidate if the difference between a job's start/end dates and its stated `duration_months` is $> 12$ months. |
| **Sum YOE Discrepancy** | Sum of individual tenures contradicts profile YOE | Flags candidate if the total months in career history divided by 12 differs from profile YOE by $> 3.0$ years. |
| **Title-Description Clashes** | Title claims devops/mobile but description matches unrelated fields | DevOps title containing React descriptions with no infra tags; Mobile title containing only QA test automation scripts. |
| **Startup Founding Anomalies** | Candidate claims working at startup before founding | Checks history against known foundation years (e.g., working at Krutrim before 2023). |

---

## 5. API Documentation

### `GET /api/candidates`
Retrieve a paginated, sorted, and filtered list of candidates.

**Query Parameters:**
* `page` (int, default: `1`): Page offset.
* `limit` (int, default: `50`): Page size.
* `search` (string, optional): Search filter for names, current company, or current title.
* `min_yoe` / `max_yoe` (float, optional): Range filter for years of experience.
* `max_notice` (int, optional): Max notice period in days.
* `location_pref` (string, optional): Substring filter for location.
* `skill` (string, optional): Foundational skill focus.
* `include_honeypots` (bool, default: `false`): Include or exclude honeypots.
* `w_exp` / `w_skills` / `w_loc` / `w_beh` (float, default: `0.25`/`0.45`/`0.15`/`0.15`): Custom weights.

**Sample Response:**
```json
{
  "total": 412,
  "page": 1,
  "limit": 15,
  "candidates": [
    {
      "candidate_id": "CAND_0042871",
      "name": "Aarav Sharma",
      "headline": "Senior ML Engineer specializing in Vector Search",
      "years_of_experience": 7.5,
      "location": "Pune",
      "current_company": "Sarvam AI",
      "current_title": "Senior AI Engineer",
      "notice_period_days": 30,
      "score": 0.8872,
      "reasoning": "Candidate is a current Senior AI Engineer at Sarvam AI with 7.5 years of experience specializing in dense embedding retrieval and vector database indexing...",
      "is_honeypot": 0,
      "honeypot_reason": null
    }
  ]
}
```

### `GET /api/candidates/{candidate_id}`
Retrieve the full profile dossier for a candidate.

**Response:**
Returns the complete JSON schema matching the `candidate_schema.json` specification.

### `GET /api/stats`
Retrieve aggregations for the recruiter dashboard overview.

**Response:**
```json
{
  "loaded": true,
  "total": 100000,
  "honeypots": 80,
  "valid": 99920,
  "avg_yoe": 6.84,
  "avg_notice": 54.2,
  "top_locations": [
    { "city": "Pune", "count": 14205 },
    { "city": "Noida", "count": 12891 }
  ]
}
```

### `POST /api/feedback`
Submit recruiter shortlist decisions.

**Request Body:**
```json
{
  "candidate_id": "CAND_0042871",
  "rating": "thumbs_up",
  "notes": "Strong candidate. Vector database experience matches JD perfectly."
}
```

### `GET /api/export`
Generates a CSV ranking of the top 100 candidates based on the specified weights (using `heapq.nsmallest` for $O(N \log K)$ top-100 selection). Matches the hackathon submission format exactly.

---

## 6. Current System Profile, Measurable Metrics & Methodology

### 6.1 Current Engineering Profile
* **Single Source of Truth (`backend/scoring/`)**:
  * `honeypot.py`: Word-boundary regex matching (`(?<!\w)...(?!\w)`) with C-level substring pre-filters to prevent false positives on `"Motorola Solutions"` (`ola`), `"Credit Suisse"` / `"Accredited"` (`cred`), etc.
  * `features.py`: Shared feature extraction and word-boundary keyword checks (preventing `"map"` from matching `"roadmap"`/`"heatmap"`/`"sitemap"`, and `"hcl"`/`"tcs"` substring false positives).
  * `normalization.py`: Bounded additive normalization `(weighted_sum + bonus) / (1.0 + 0.15) * penalty_product` in `[0.0, 1.0]` without top-end clipping ties.
  * `scoring.py`: Unified `compute_dynamic_score`, `evaluate_candidate`, and `generate_reasoning` imported by both `backend/scripts/ingest.py` and `backend/app/main.py`.
* **API Hardening (`backend/app/main.py`)**: Explicit `CORS_ORIGINS` allowlist (defaulting to `http://localhost:5173,http://127.0.0.1:5173`) instead of wildcard `*` with credentials; explicit exception handling and logging replacing bare `except: pass`.
* **Automated Tests (`backend/tests/`)**: 15 `pytest` tests covering positive/negative honeypot cases, word-boundary keyword matching, normalization tie-prevention, ranking metric helpers, and API CORS/endpoints.

### 6.2 Ranking Quality Metrics
| Metric | Baseline | Current | Notes |
| --- | --- | --- | --- |
| `Precision@10` (`Strong` + `Maybe`) | `0.60` | `0.60` | 6 of 10 slots filled; all 6 returned are `Strong` (1) or `Maybe` (5) |
| `Precision@10` (`Strong` only) | `0.10` | `0.10` | 1 `Strong` candidate in the 50-candidate pool (`CAND_0000031`) |
| `NDCG@10` | `0.9409` | `0.9409` | Graded relevance: `Strong=2`, `Maybe=1`, `No=0` |

**How Ranking Metrics Were Obtained**:
1. All 50 candidates in `[PUB] India_runs_data_and_ai_challenge/India_runs_data_and_ai_challenge/sample_candidates.json` were manually labeled against `job_description.txt` as `Strong` (1), `Maybe` (6), or `No` (43) in `backend/eval/eval_set.json`.
2. `python backend/eval/evaluate.py` scores all 50 candidates with `scoring.scoring.evaluate_candidate`, sorts descending by score, and computes `Precision@10` and `NDCG@10` using exponential gain $(2^{\text{rel}} - 1) / \log_2(\text{rank} + 1)$.

### 6.3 Performance Benchmarks (100,000 Records)
| Metric | Baseline (Before) | Current (After) | Change |
| --- | --- | --- | --- |
| Ingestion Time | `32.24 s` | `61.69 s` | `+29.45 s` (word-boundary regexes + feature checks) |
| SQLite DB Size | `595.84 MB` | `595.84 MB` | Unchanged |
| Cache Load Time | `13.01 s` | `32.98 s` | `+19.97 s` (precomputed `search_text`/`loc_lower` + regexes) |
| Cache RAM Delta | `226.64 MB` | `249.75 MB` | `+23.11 MB` (total RSS `306.99 MB`) |
| Cold API p50 / p95 | `13,736.09 ms` / `14,655.74 ms` | `33,083.77 ms` / `34,305.36 ms` | Reflects cache reload on cold start |
| Warm API p50 / p95 | `309.13 ms` / `320.04 ms` | `257.20 ms` / `270.00 ms` | **-16.8% p50** / **-15.6% p95** |
| Re-rank p50 / p95 | `294.97 ms` / `311.13 ms` | `248.59 ms` / `258.10 ms` | **-15.7% p50** / **-17.0% p95** |

**How Performance Metrics Were Obtained**:
* Measured with `python backend/scripts/benchmark.py --count 100000 --warm-iters 20 --cold-iters 3`.
* Because the full 100k `candidates.jsonl` is not bundled in the repository, `benchmark.py` deterministically replicates the 50 records in `sample_candidates.json` into a 100,000-line temporary JSONL file (`cand_000000`–`cand_099999`), ingests them into a temporary SQLite database, measures process RSS via `psutil.Process.memory_info().rss`, and times `/api/candidates?page=1&limit=50` via FastAPI `TestClient` with `time.perf_counter()`.
