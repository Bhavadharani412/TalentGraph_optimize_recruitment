import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Path to candidates database (check challenge folder first, then local fallback)
CHALLENGE_DB_PATH = "d:/india-runs/[PUB] India_runs_data_and_ai_challenge/India_runs_data_and_ai_challenge/candidates.db"
LOCAL_DB_PATH = os.path.join(BASE_DIR, "database", "candidates.db")

DB_PATH = CHALLENGE_DB_PATH if os.path.exists(CHALLENGE_DB_PATH) else LOCAL_DB_PATH
REF_DATE_STR = "2026-06-28"
