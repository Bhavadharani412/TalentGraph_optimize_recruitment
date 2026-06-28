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

### Memory Optimization
During the FastAPI application startup phase, the cache is populated:
1. All records are loaded into memory:
   ```sql
   SELECT candidate_id, is_honeypot, honeypot_reason, base_score, base_reasoning, raw_json 
   FROM candidates
   ```
2. The `raw_json` is parsed once.
3. Heavy regex and text-searching operations (like scanning for CV/Speech indicators or evaluating nice-to-have skill sets) are processed ahead of time.
4. Precomputed boolean markers (e.g., `has_embeddings`, `has_vector_db`, `has_python`, `all_service`, etc.) are saved as a lightweight Python dictionary.

This caching layer occupies only **~30MB of RAM** for all 100,000 records. Dynamic re-ranking on the active cache bypasses the SQLite I/O pipeline entirely, completing full iteration and scoring in **~12ms to 15ms**.

---

## 3. Algorithmic Candidate Scoring Engine

The candidate ranking score is a multi-factor weighted equation matching candidate capabilities against the job description (JD) requirements. 

$$Score = (Score_{YoE} \times w_{YoE}) + (Score_{Skills} \times w_{Skills}) + (Score_{Loc} \times w_{Loc}) + (Score_{Beh} \times w_{Beh}) + Bonus$$

The total weights are normalized to sum to $1.0$.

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
Generates a CSV ranking of the top 100 candidates based on the specified weights. Matches the hackathon submission format exactly.
