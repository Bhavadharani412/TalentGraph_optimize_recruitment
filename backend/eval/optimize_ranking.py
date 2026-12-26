"""Optuna-based Learning-to-Rank (LTR) weight optimization for hybrid candidate scoring.

Tunes the 4 rule-based factor weights (`w_exp`, `w_skills`, `w_loc`, `w_beh`) and the
hybrid `semantic_weight` on a stratified validation split of `eval_set.json` to
maximize NDCG@10, while keeping a held-out test split strictly unseen during tuning.

Usage:
    python backend/eval/optimize_ranking.py --n-trials 100
    python backend/eval/optimize_ranking.py --n-trials 100 --update-config
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path
from typing import Any

import optuna
import yaml

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from app.config import DEFAULT_SCORING_CONFIG_PATH
from eval.evaluate import EVAL_SET_PATH, SAMPLE_PATH, ndcg_at_k, precision_at_k
from scoring.embeddings import (
    DEFAULT_JD_QUERY,
    FaissCandidateIndex,
    build_candidate_text,
    embed_text,
    embed_texts,
)
from scoring.features import extract_candidate_features
from scoring.honeypot import is_honeypot
from scoring.normalization import normalize_weights
from scoring.scoring import compute_dynamic_score

DEFAULT_STUDY_DB = os.path.join(BACKEND_DIR, "eval", "optuna_study.db")
DEFAULT_STUDY_NAME = "talentgraph-ltr-weights"


def load_eval_dataset(
    eval_set_path: str | Path = EVAL_SET_PATH,
    sample_path: str | Path = SAMPLE_PATH,
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Load labeled candidate pool and ground-truth relevance labels."""
    with open(eval_set_path, "r", encoding="utf-8") as f:
        eval_data = json.load(f)
    labels: dict[str, str] = {
        cid: info["label"] for cid, info in eval_data["candidates"].items()
    }
    with open(sample_path, "r", encoding="utf-8") as f:
        candidates: list[dict[str, Any]] = json.load(f)
    return candidates, labels


def stratified_split(
    candidates: list[dict[str, Any]],
    labels: dict[str, str],
    val_ratio: float = 0.6,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, str], list[dict[str, Any]], dict[str, str]]:
    """Deterministically split candidates into validation and held-out test sets by label.

    For singleton label buckets (e.g. a single 'Strong' candidate), the item is placed
    in the validation split so the optimizer has a positive anchor, while the held-out
    test set retains remaining 'Maybe' and 'No' strata for unbiased evaluation.
    """
    if not 0.0 < val_ratio < 1.0:
        raise ValueError(f"val_ratio must be in (0, 1), got {val_ratio}")

    rng = random.Random(seed)
    buckets: dict[str, list[dict[str, Any]]] = {}
    for cand in candidates:
        lbl = labels.get(cand["candidate_id"], "No")
        buckets.setdefault(lbl, []).append(cand)

    val_cands: list[dict[str, Any]] = []
    test_cands: list[dict[str, Any]] = []

    for lbl in sorted(buckets.keys()):
        group = list(buckets[lbl])
        rng.shuffle(group)
        if len(group) == 1:
            val_cands.extend(group)
            continue
        n_val = max(1, min(len(group) - 1, round(len(group) * val_ratio)))
        val_cands.extend(group[:n_val])
        test_cands.extend(group[n_val:])

    val_labels = {c["candidate_id"]: labels.get(c["candidate_id"], "No") for c in val_cands}
    test_labels = {c["candidate_id"]: labels.get(c["candidate_id"], "No") for c in test_cands}
    return val_cands, val_labels, test_cands, test_labels


def precompute_candidate_records(
    candidates: list[dict[str, Any]],
    use_semantic: bool = True,
) -> list[dict[str, Any]]:
    """Precompute honeypot status, rule features, and semantic cosine similarities."""
    sem_scores_by_id: dict[str, float] = {}
    if use_semantic and candidates:
        cids = [c["candidate_id"] for c in candidates]
        texts = [build_candidate_text(c) for c in candidates]
        mat = embed_texts(texts, enrich=False)
        index = FaissCandidateIndex()
        index.build(cids, mat)
        q_vec = embed_text(DEFAULT_JD_QUERY)
        sims = index.score_all(q_vec)
        sem_scores_by_id = {cid: float(sims[idx]) for idx, cid in enumerate(cids)}

    records: list[dict[str, Any]] = []
    for cand in candidates:
        cid = cand["candidate_id"]
        hp, _ = is_honeypot(cand)
        feat = None if hp else extract_candidate_features(cand)
        records.append(
            {
                "candidate_id": cid,
                "is_honeypot": hp,
                "features": feat,
                "semantic_score": sem_scores_by_id.get(cid) if use_semantic else None,
            }
        )
    return records


def evaluate_weights_on_records(
    records: list[dict[str, Any]],
    labels: dict[str, str],
    *,
    w_exp: float,
    w_skills: float,
    w_loc: float,
    w_beh: float,
    semantic_weight: float,
    k: int = 10,
) -> dict[str, float]:
    """Score precomputed candidate records with given weights and compute ranking metrics."""
    nw_exp, nw_skills, nw_loc, nw_beh = normalize_weights(w_exp, w_skills, w_loc, w_beh)
    scored: list[tuple[str, float]] = []
    for rec in records:
        if rec["is_honeypot"] or rec["features"] is None:
            continue
        score = compute_dynamic_score(
            rec["features"],
            w_exp=nw_exp,
            w_skills=nw_skills,
            w_loc=nw_loc,
            w_beh=nw_beh,
            semantic_score=rec["semantic_score"],
            semantic_weight=semantic_weight,
        )
        if score is not None:
            scored.append((rec["candidate_id"], score))

    scored.sort(key=lambda x: (-round(x[1], 6), x[0]))
    ranked_ids = [cid for cid, _ in scored]
    return {
        "ndcg_at_10": ndcg_at_k(ranked_ids, labels, k=k),
        "precision_at_10_relevant": precision_at_k(ranked_ids, labels, k=k, min_grade=1),
        "precision_at_10_strong": precision_at_k(ranked_ids, labels, k=k, min_grade=2),
        "returned_count": float(len(ranked_ids)),
    }


def extract_normalized_params(params: dict[str, Any]) -> dict[str, float]:
    """Convert raw Optuna trial parameters into normalized weights summing to 1.0."""
    nw_exp, nw_skills, nw_loc, nw_beh = normalize_weights(
        params["raw_w_exp"],
        params["raw_w_skills"],
        params["raw_w_loc"],
        params["raw_w_beh"],
    )
    sw = round(float(params["semantic_weight"]), 4)
    return {
        "w_exp": round(nw_exp, 4),
        "w_skills": round(nw_skills, 4),
        "w_loc": round(nw_loc, 4),
        "w_beh": round(nw_beh, 4),
        "semantic_weight": sw,
        "rule_weight": round(1.0 - sw, 4),
    }


def update_scoring_config_yaml(
    best_weights: dict[str, float],
    config_path: str | Path = DEFAULT_SCORING_CONFIG_PATH,
) -> None:
    """Persist best-found hybrid and factor weights into scoring_config.yaml."""
    path = Path(config_path)
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    data.setdefault("hybrid", {})
    data["hybrid"]["semantic_weight"] = best_weights["semantic_weight"]
    data["hybrid"]["rule_weight"] = best_weights["rule_weight"]

    data.setdefault("factor_weights", {})
    data["factor_weights"]["experience"] = best_weights["w_exp"]
    data["factor_weights"]["skills"] = best_weights["w_skills"]
    data["factor_weights"]["location"] = best_weights["w_loc"]
    data["factor_weights"]["behavioral"] = best_weights["w_beh"]

    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False)


def run_optimization(
    *,
    n_trials: int = 100,
    val_ratio: float = 0.6,
    seed: int = 42,
    storage: str | None = None,
    study_name: str = DEFAULT_STUDY_NAME,
    use_semantic: bool = True,
    update_config: bool = False,
    config_path: str | Path = DEFAULT_SCORING_CONFIG_PATH,
) -> dict[str, Any]:
    """Run an Optuna study on the validation split and evaluate on the held-out test split."""
    candidates, labels = load_eval_dataset()
    val_cands, val_labels, test_cands, test_labels = stratified_split(
        candidates, labels, val_ratio=val_ratio, seed=seed
    )

    val_records = precompute_candidate_records(val_cands, use_semantic=use_semantic)
    test_records = precompute_candidate_records(test_cands, use_semantic=use_semantic)

    resolved_storage = storage or f"sqlite:///{Path(DEFAULT_STUDY_DB).as_posix()}"
    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(
        study_name=study_name,
        storage=resolved_storage,
        direction="maximize",
        sampler=sampler,
        load_if_exists=True,
    )

    def objective(trial: optuna.Trial) -> float:
        raw_exp = trial.suggest_float("raw_w_exp", 0.05, 1.0)
        raw_skills = trial.suggest_float("raw_w_skills", 0.05, 1.0)
        raw_loc = trial.suggest_float("raw_w_loc", 0.05, 1.0)
        raw_beh = trial.suggest_float("raw_w_beh", 0.05, 1.0)
        semantic_weight = trial.suggest_float("semantic_weight", 0.0, 1.0)

        nw_exp, nw_skills, nw_loc, nw_beh = normalize_weights(
            raw_exp, raw_skills, raw_loc, raw_beh
        )
        trial.set_user_attr("w_exp", round(nw_exp, 4))
        trial.set_user_attr("w_skills", round(nw_skills, 4))
        trial.set_user_attr("w_loc", round(nw_loc, 4))
        trial.set_user_attr("w_beh", round(nw_beh, 4))
        trial.set_user_attr("rule_weight", round(1.0 - semantic_weight, 4))

        metrics = evaluate_weights_on_records(
            val_records,
            val_labels,
            w_exp=nw_exp,
            w_skills=nw_skills,
            w_loc=nw_loc,
            w_beh=nw_beh,
            semantic_weight=semantic_weight,
        )
        return metrics["ndcg_at_10"]

    study.optimize(objective, n_trials=n_trials)

    best_weights = extract_normalized_params(study.best_params)
    val_metrics = evaluate_weights_on_records(
        val_records,
        val_labels,
        w_exp=best_weights["w_exp"],
        w_skills=best_weights["w_skills"],
        w_loc=best_weights["w_loc"],
        w_beh=best_weights["w_beh"],
        semantic_weight=best_weights["semantic_weight"],
    )
    test_metrics = evaluate_weights_on_records(
        test_records,
        test_labels,
        w_exp=best_weights["w_exp"],
        w_skills=best_weights["w_skills"],
        w_loc=best_weights["w_loc"],
        w_beh=best_weights["w_beh"],
        semantic_weight=best_weights["semantic_weight"],
    )

    if update_config:
        update_scoring_config_yaml(best_weights, config_path=config_path)

    return {
        "study_name": study_name,
        "storage": resolved_storage,
        "n_trials": len(study.trials),
        "best_trial_number": study.best_trial.number,
        "best_validation_ndcg_at_10": round(study.best_value, 4),
        "best_weights": best_weights,
        "validation_split_size": len(val_cands),
        "test_split_size": len(test_cands),
        "validation_metrics": {k: round(v, 4) for k, v in val_metrics.items()},
        "held_out_test_metrics": {k: round(v, 4) for k, v in test_metrics.items()},
        "config_updated": update_config,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Optimize TalentGraph ranking weights with Optuna.")
    parser.add_argument("--n-trials", type=int, default=100, help="Number of Optuna trials to run.")
    parser.add_argument("--val-ratio", type=float, default=0.6, help="Validation split fraction (0, 1).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for split and TPE sampler.")
    parser.add_argument("--storage", type=str, default=None, help="Optuna storage URL (defaults to local SQLite).")
    parser.add_argument("--study-name", type=str, default=DEFAULT_STUDY_NAME, help="Optuna study name.")
    parser.add_argument("--update-config", action="store_true", help="Write best weights to scoring_config.yaml.")
    args = parser.parse_args()

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    summary = run_optimization(
        n_trials=args.n_trials,
        val_ratio=args.val_ratio,
        seed=args.seed,
        storage=args.storage,
        study_name=args.study_name,
        update_config=args.update_config,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
