"""Offline ranking evaluation script (Precision@10, NDCG@10).

Usage:
    python eval/evaluate.py
"""

import json
import math
import os
import sys

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO_DIR = os.path.dirname(BACKEND_DIR)
SAMPLE_PATH = os.path.join(
    REPO_DIR,
    "[PUB] India_runs_data_and_ai_challenge",
    "India_runs_data_and_ai_challenge",
    "sample_candidates.json",
)
EVAL_SET_PATH = os.path.join(BACKEND_DIR, "eval", "eval_set.json")

if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

LABEL_GAIN = {"Strong": 2, "Maybe": 1, "No": 0}


def precision_at_k(ranked_ids: list[str], labels: dict[str, str], k: int = 10, min_grade: int = 1) -> float:
    """Fraction of top-k ranked candidates with relevance grade >= min_grade."""
    if k <= 0:
        return 0.0
    top_k = ranked_ids[:k]
    if not top_k:
        return 0.0
    hits = sum(1 for cid in top_k if LABEL_GAIN.get(labels.get(cid, "No"), 0) >= min_grade)
    return hits / k


def dcg_at_k(relevances: list[int], k: int = 10) -> float:
    total = 0.0
    for idx, rel in enumerate(relevances[:k]):
        total += (2 ** rel - 1) / math.log2(idx + 2)
    return total


def ndcg_at_k(ranked_ids: list[str], labels: dict[str, str], k: int = 10) -> float:
    """Normalized Discounted Cumulative Gain at k using Strong=2, Maybe=1, No=0."""
    rels = [LABEL_GAIN.get(labels.get(cid, "No"), 0) for cid in ranked_ids[:k]]
    actual_dcg = dcg_at_k(rels, k)
    ideal_rels = sorted((LABEL_GAIN.get(lbl, 0) for lbl in labels.values()), reverse=True)
    ideal_dcg = dcg_at_k(ideal_rels, k)
    if ideal_dcg == 0.0:
        return 0.0
    return actual_dcg / ideal_dcg


def evaluate_current_ranker() -> dict:
    with open(EVAL_SET_PATH, "r", encoding="utf-8") as f:
        eval_data = json.load(f)
    labels = {cid: info["label"] for cid, info in eval_data["candidates"].items()}

    with open(SAMPLE_PATH, "r", encoding="utf-8") as f:
        candidates = json.load(f)

    # Use unified scoring if available, else fall back to ingest.evaluate_candidate
    try:
        from scoring.scoring import evaluate_candidate
        source = "scoring.scoring"
    except ImportError:
        from scripts.ingest import evaluate_candidate
        source = "scripts.ingest"

    scored = []
    for cand in candidates:
        cid = cand["candidate_id"]
        score, reasoning = evaluate_candidate(cand)
        if score is not None:
            scored.append((cid, score, reasoning))

    scored.sort(key=lambda x: (-round(x[1], 6), x[0]))
    ranked_ids = [x[0] for x in scored]

    return {
        "scorer": source,
        "evaluated_pool": len(candidates),
        "returned_count": len(ranked_ids),
        "precision_at_10_relevant": round(precision_at_k(ranked_ids, labels, k=10, min_grade=1), 4),
        "precision_at_10_strong": round(precision_at_k(ranked_ids, labels, k=10, min_grade=2), 4),
        "ndcg_at_10": round(ndcg_at_k(ranked_ids, labels, k=10), 4),
        "top_10": [
            {"rank": i + 1, "candidate_id": cid, "score": round(sc, 4), "label": labels.get(cid, "No")}
            for i, (cid, sc, _) in enumerate(scored[:10])
        ],
    }


if __name__ == "__main__":
    print(json.dumps(evaluate_current_ranker(), indent=2))
