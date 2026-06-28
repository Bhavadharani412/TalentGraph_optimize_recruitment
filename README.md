# TalentGraph AI — Hiring Intelligence & Discovery System

TalentGraph AI is an interactive candidate discovery and ranking system designed for the founding Senior AI Engineer role at Redrob AI. The system processes a dataset of 100,000 candidates, performs multi-factor scoring (experience, skills, locations, availability), flags honeypot accounts with subtly inconsistent histories, and presents candidate profiles on a dashboard.

## System Architecture

```mermaid
graph TD
    Data[candidates.jsonl] --> Ingestion[ingest.py]
    Ingestion --> DB[(SQLite candidates.db)]
    DB --> Backend[FastAPI Server]
    Backend --> MemoryCache[In-Memory RAM Cache]
    MemoryCache --> API[REST endpoints]
    API --> Frontend[React / Vite Dashboard]
    Frontend --> Interaction[Search, Filters, Custom Weights, Export]
```

## Folder Structure

```
d:\india-runs\
├── backend/
│   ├── app/
│   │   ├── __init__.py
│   │   ├── config.py
│   │   ├── main.py
│   │   └── services.py
│   ├── scripts/
│   │   └── ingest.py
│   ├── requirements.txt
│   └── run.py
├── frontend/ (initialized via Vite)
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

## Running the Application

### 1. Ingest Data
Ensure `candidates.jsonl` is present in `[PUB] India_runs_data_and_ai_challenge\India_runs_data_and_ai_challenge\candidates.jsonl`, then run:
```bash
cd backend
python scripts/ingest.py
```
*Note: A pre-ingested database exists in the challenge folder.*

### 2. Start the Backend
From the `backend` folder, run:
```bash
pip install -r requirements.txt
python run.py
```
The API will run at `http://127.0.0.1:8000`.

### 3. Start the Frontend
From the `frontend` folder, run:
```bash
npm install
npm run dev
```
The dashboard will run at `http://localhost:5173`.
