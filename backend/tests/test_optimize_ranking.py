import os
import sqlite3
import sys

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from eval.optimize_ranking import (
    extract_normalized_params,
    load_eval_dataset,
    run_optimization,
    stratified_split,
)


def test_stratified_split_is_disjoint_and_deterministic():
    candidates, labels = load_eval_dataset()
    val_1, val_lbl_1, test_1, test_lbl_1 = stratified_split(
        candidates, labels, val_ratio=0.6, seed=42
    )
    val_2, _, test_2, _ = stratified_split(candidates, labels, val_ratio=0.6, seed=42)

    val_ids = {c["candidate_id"] for c in val_1}
    test_ids = {c["candidate_id"] for c in test_1}

    assert val_ids.isdisjoint(test_ids)
    assert len(val_ids) + len(test_ids) == len(candidates)
    assert [c["candidate_id"] for c in val_1] == [c["candidate_id"] for c in val_2]
    assert [c["candidate_id"] for c in test_1] == [c["candidate_id"] for c in test_2]
    assert any(lbl == "Maybe" for lbl in test_lbl_1.values())
    assert any(lbl in ("Strong", "Maybe") for lbl in val_lbl_1.values())


def test_extract_normalized_params_sums_to_one():
    weights = extract_normalized_params(
        {
            "raw_w_exp": 0.2,
            "raw_w_skills": 0.6,
            "raw_w_loc": 0.1,
            "raw_w_beh": 0.1,
            "semantic_weight": 0.35,
        }
    )
    factor_sum = weights["w_exp"] + weights["w_skills"] + weights["w_loc"] + weights["w_beh"]
    assert abs(factor_sum - 1.0) < 1e-3
    assert abs((weights["semantic_weight"] + weights["rule_weight"]) - 1.0) < 1e-6


def test_optuna_study_logs_to_sqlite_and_optimizes_ndcg(tmp_path):
    db_path = tmp_path / "test_study.db"
    storage_url = f"sqlite:///{db_path.as_posix()}"

    summary = run_optimization(
        n_trials=8,
        val_ratio=0.6,
        seed=42,
        storage=storage_url,
        study_name="test-ltr-study",
        use_semantic=False,
        update_config=False,
    )

    assert summary["n_trials"] == 8
    assert 0.0 <= summary["best_validation_ndcg_at_10"] <= 1.0
    assert 0.0 <= summary["held_out_test_metrics"]["ndcg_at_10"] <= 1.0
    assert db_path.exists()

    conn = sqlite3.connect(db_path)
    trials_count = conn.execute("SELECT COUNT(*) FROM trials").fetchone()[0]
    conn.close()
    assert trials_count == 8
