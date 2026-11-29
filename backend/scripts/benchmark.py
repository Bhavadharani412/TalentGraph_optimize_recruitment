"""Benchmark script for TalentGraph AI ingestion, cache RAM, API latency, and re-ranking.

Usage:
    python scripts/benchmark.py --count 100000
"""

import argparse
import json
import os
import statistics
import sys
import tempfile
import time

import psutil
from fastapi.testclient import TestClient

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO_DIR = os.path.dirname(BACKEND_DIR)
SAMPLE_PATH = os.path.join(
    REPO_DIR,
    "[PUB] India_runs_data_and_ai_challenge",
    "India_runs_data_and_ai_challenge",
    "sample_candidates.json",
)

if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)


def generate_synthetic_jsonl(sample_path: str, out_jsonl: str, count: int) -> None:
    """Replicate sample_candidates.json deterministically up to `count` records."""
    with open(sample_path, "r", encoding="utf-8") as f:
        samples = json.load(f)

    n = len(samples)
    with open(out_jsonl, "w", encoding="utf-8") as out:
        for i in range(count):
            rec = json.loads(json.dumps(samples[i % n]))
            rec["candidate_id"] = f"cand_{i:06d}"
            out.write(json.dumps(rec) + "\n")


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    sorted_vals = sorted(values)
    idx = min(len(sorted_vals) - 1, max(0, int(round((pct / 100.0) * (len(sorted_vals) - 1)))))
    return sorted_vals[idx]


def run_benchmark(count: int, warm_iters: int = 30, cold_iters: int = 5) -> dict:
    process = psutil.Process(os.getpid())

    with tempfile.TemporaryDirectory() as tmpdir:
        jsonl_path = os.path.join(tmpdir, "candidates.jsonl")
        db_path = os.path.join(tmpdir, "candidates.db")

        generate_synthetic_jsonl(SAMPLE_PATH, jsonl_path, count)

        # 1. Measure ingestion
        import scripts.ingest as ingest_mod

        t0 = time.perf_counter()
        conn = ingest_mod.init_db(db_path)
        cursor = conn.cursor()
        batch = []
        inserted = 0
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                cand = json.loads(line)
                honeypot, hp_reason = ingest_mod.is_honeypot(cand)
                if not honeypot:
                    eval_res = ingest_mod.evaluate_candidate(cand)
                    if eval_res[0] is not None:
                        score, reasoning = eval_res
                    else:
                        score, reasoning = 0.0, eval_res[1]
                else:
                    score, reasoning = 0.0, f"Excluded: Honeypot ({hp_reason})"

                profile = cand.get("profile", {})
                signals = cand.get("redrob_signals", {})
                batch.append((
                    cand.get("candidate_id"),
                    profile.get("anonymized_name"),
                    profile.get("headline"),
                    profile.get("summary"),
                    profile.get("location"),
                    profile.get("country"),
                    profile.get("years_of_experience", 0.0),
                    profile.get("current_title"),
                    profile.get("current_company"),
                    1 if honeypot else 0,
                    hp_reason if honeypot else None,
                    score,
                    reasoning,
                    signals.get("notice_period_days", 90),
                    1 if signals.get("willing_to_relocate") else 0,
                    signals.get("last_active_date"),
                    signals.get("recruiter_response_rate", 0.0),
                    signals.get("github_activity_score", -1.0),
                    json.dumps(cand),
                ))
                if len(batch) >= 2000:
                    cursor.executemany(
                        "INSERT OR REPLACE INTO candidates VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        batch,
                    )
                    conn.commit()
                    inserted += len(batch)
                    batch = []
        if batch:
            cursor.executemany(
                "INSERT OR REPLACE INTO candidates VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                batch,
            )
            conn.commit()
            inserted += len(batch)
        conn.close()
        ingest_sec = time.perf_counter() - t0
        db_size_mb = os.path.getsize(db_path) / (1024 * 1024)

        # 2. Measure cache load & RAM
        import app.config as cfg
        import app.main as main_mod

        cfg.DB_PATH = db_path
        main_mod.DB_PATH = db_path
        main_mod.CANDIDATES_CACHE = []

        ram_before_mb = process.memory_info().rss / (1024 * 1024)
        t_load0 = time.perf_counter()
        main_mod.ensure_feedback_table()
        main_mod.preprocess_candidates()
        cache_load_sec = time.perf_counter() - t_load0
        ram_after_mb = process.memory_info().rss / (1024 * 1024)
        ram_delta_mb = max(0.0, ram_after_mb - ram_before_mb)

        # 3. Measure Cold API p50/p95 (cache cleared before each request)
        client = TestClient(main_mod.app)
        cold_ms = []
        for _ in range(cold_iters):
            main_mod.CANDIDATES_CACHE = []
            t_c0 = time.perf_counter()
            resp = client.get("/api/candidates?page=1&limit=50")
            assert resp.status_code == 200
            cold_ms.append((time.perf_counter() - t_c0) * 1000.0)

        # 4. Measure Warm API p50/p95
        warm_ms = []
        for i in range(warm_iters):
            w_exp = 0.20 + (i % 3) * 0.05
            w_skills = 0.45 - (i % 3) * 0.05
            t_w0 = time.perf_counter()
            resp = client.get(
                f"/api/candidates?page=1&limit=50&w_exp={w_exp}&w_skills={w_skills}&w_loc=0.15&w_beh=0.20"
            )
            assert resp.status_code == 200
            warm_ms.append((time.perf_counter() - t_w0) * 1000.0)

        # 5. Measure pure re-ranking time (scoring + top-k/sort over cache)
        rerank_ms = []
        for i in range(warm_iters):
            t_r0 = time.perf_counter()
            scored = []
            for cand in main_mod.CANDIDATES_CACHE:
                if cand["is_honeypot"]:
                    continue
                s = main_mod.compute_dynamic_score(cand, 0.25, 0.45, 0.15, 0.15)
                if s is not None:
                    scored.append((round(s, 4), cand["candidate_id"]))
            scored.sort(key=lambda x: (-x[0], x[1]))
            _ = scored[:50]
            rerank_ms.append((time.perf_counter() - t_r0) * 1000.0)

        return {
            "count": inserted,
            "ingestion_sec": round(ingest_sec, 3),
            "db_size_mb": round(db_size_mb, 2),
            "cache_load_sec": round(cache_load_sec, 3),
            "ram_delta_mb": round(ram_delta_mb, 2),
            "ram_total_mb": round(ram_after_mb, 2),
            "cold_api_p50_ms": round(statistics.median(cold_ms), 2),
            "cold_api_p95_ms": round(percentile(cold_ms, 95), 2),
            "warm_api_p50_ms": round(statistics.median(warm_ms), 2),
            "warm_api_p95_ms": round(percentile(warm_ms, 95), 2),
            "rerank_p50_ms": round(statistics.median(rerank_ms), 2),
            "rerank_p95_ms": round(percentile(rerank_ms, 95), 2),
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=100000)
    parser.add_argument("--warm-iters", type=int, default=30)
    parser.add_argument("--cold-iters", type=int, default=5)
    args = parser.parse_args()

    results = run_benchmark(args.count, warm_iters=args.warm_iters, cold_iters=args.cold_iters)
    print(json.dumps(results, indent=2))
