"""Benchmark script for TalentGraph AI ingestion, cache RAM, API latency, and re-ranking.

Usage:
    python -m backend.scripts.benchmark --count 100000
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import tempfile
import time
from pathlib import Path

import psutil
from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.state import app_state
from backend.core.settings import DatasetMode, get_settings
from backend.data.ingestion import ingest_dataset


def generate_synthetic_jsonl(sample_path: Path, out_jsonl: Path, count: int) -> None:
    """Replicate sample_candidates.json deterministically up to `count` records."""
    with sample_path.open("r", encoding="utf-8") as f:
        samples = json.load(f)

    n = len(samples)
    with out_jsonl.open("w", encoding="utf-8") as out:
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
    sample_path = get_settings().resolved_sample_data_path

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_root = Path(tmpdir)
        jsonl_path = tmp_root / "candidates.jsonl"
        db_path = tmp_root / "candidates.db"

        generate_synthetic_jsonl(sample_path, jsonl_path, count)

        ingest_summary = ingest_dataset(
            mode=DatasetMode.SAMPLE,
            db_path=db_path,
            input_path=jsonl_path,
            batch_size=1000,
            compute_embeddings=False,
        )
        db_size_mb = db_path.stat().st_size / (1024 * 1024)

        app_state.db_path = db_path
        app_state.cache.clear()
        client = TestClient(app)

        rss_before = process.memory_info().rss
        t_cache0 = time.perf_counter()
        app_state.load_cache()
        cache_load_s = time.perf_counter() - t_cache0
        rss_after = process.memory_info().rss
        rss_delta_mb = (rss_after - rss_before) / (1024 * 1024)

        cold_times_ms = []
        for _ in range(cold_iters):
            app_state.cache.clear()
            t0 = time.perf_counter()
            resp = client.get("/api/candidates?page=1&limit=50")
            assert resp.status_code == 200
            cold_times_ms.append((time.perf_counter() - t0) * 1000.0)

        warm_times_ms = []
        for _ in range(warm_iters):
            t0 = time.perf_counter()
            resp = client.get("/api/candidates?page=1&limit=50")
            assert resp.status_code == 200
            warm_times_ms.append((time.perf_counter() - t0) * 1000.0)

        rerank_times_ms = []
        for i in range(warm_iters):
            w_exp = 0.1 + (i % 5) * 0.1
            w_skills = 0.6 - (i % 5) * 0.05
            t0 = time.perf_counter()
            resp = client.get(
                f"/api/candidates?page=1&limit=50&w_exp={w_exp:.2f}&w_skills={w_skills:.2f}&w_loc=0.15&w_beh=0.15"
            )
            assert resp.status_code == 200
            rerank_times_ms.append((time.perf_counter() - t0) * 1000.0)

        return {
            "record_count": count,
            "ingestion_seconds": ingest_summary["elapsed_seconds"],
            "db_size_mb": round(db_size_mb, 2),
            "cache_load_seconds": round(cache_load_s, 3),
            "cache_rss_delta_mb": round(rss_delta_mb, 2),
            "total_rss_mb": round(rss_after / (1024 * 1024), 2),
            "cold_api_ms": {
                "p50": round(statistics.median(cold_times_ms), 2),
                "p95": round(percentile(cold_times_ms, 95), 2),
            },
            "warm_api_ms": {
                "p50": round(statistics.median(warm_times_ms), 2),
                "p95": round(percentile(warm_times_ms, 95), 2),
            },
            "rerank_api_ms": {
                "p50": round(statistics.median(rerank_times_ms), 2),
                "p95": round(percentile(rerank_times_ms, 95), 2),
            },
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark TalentGraph AI.")
    parser.add_argument("--count", type=int, default=100000)
    parser.add_argument("--warm-iters", type=int, default=30)
    parser.add_argument("--cold-iters", type=int, default=5)
    args = parser.parse_args()
    print(json.dumps(run_benchmark(args.count, args.warm_iters, args.cold_iters), indent=2))


if __name__ == "__main__":
    main()
