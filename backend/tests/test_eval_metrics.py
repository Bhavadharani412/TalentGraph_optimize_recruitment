import os
import sys

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from eval.evaluate import evaluate_current_ranker, ndcg_at_k, precision_at_k


def test_precision_and_ndcg_helpers():
    labels = {"a": "Strong", "b": "Maybe", "c": "No", "d": "No"}
    assert precision_at_k(["a", "b", "c", "d"], labels, k=2, min_grade=1) == 1.0
    assert precision_at_k(["a", "b", "c", "d"], labels, k=2, min_grade=2) == 0.5
    assert ndcg_at_k(["a", "b", "c", "d"], labels, k=4) == 1.0
    assert ndcg_at_k(["c", "d", "b", "a"], labels, k=4) < 1.0


def test_evaluate_current_ranker_runs():
    res = evaluate_current_ranker()
    assert res["scorer"] == "scoring.scoring"
    assert res["evaluated_pool"] == 50
    assert 0.0 <= res["precision_at_10_relevant"] <= 1.0
    assert 0.0 <= res["ndcg_at_10"] <= 1.0
