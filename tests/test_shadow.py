"""Тести app/shadow.py — кроки 8-9, поглиблений рівень."""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

pytestmark = pytest.mark.advanced

from app.metrics import compute_metrics
from app.sampling import select_uncertain_cases
from app.shadow import mcnemar_test, recommend_rollout


def test_mcnemar_identical_predictions_have_no_significant_difference():
    true = pd.Series(["POSITIVE"] * 10 + ["NEGATIVE"] * 10)
    pred_a = true.copy()
    pred_b = true.copy()
    result = mcnemar_test(true, pred_a, pred_b)
    assert result["b"] == 0
    assert result["c"] == 0
    assert result["p_value"] == 1.0


def test_mcnemar_detects_asymmetric_disagreement():
    # 12 прикладів, де A завжди помиляється, а B завжди права
    true = pd.Series(["POSITIVE"] * 12)
    pred_a = pd.Series(["NEGATIVE"] * 12)
    pred_b = pd.Series(["POSITIVE"] * 12)
    result = mcnemar_test(true, pred_a, pred_b)
    assert result["b"] == 0
    assert result["c"] == 12
    assert result["p_value"] < 0.001


def test_mcnemar_symmetric_disagreement_is_not_significant():
    # порівну прикладів на користь кожної моделі -> немає підстав
    # вважати одну кращою за іншу
    true = pd.Series(["POSITIVE"] * 10)
    pred_a = pd.Series(["POSITIVE"] * 5 + ["NEGATIVE"] * 5)
    pred_b = pd.Series(["NEGATIVE"] * 5 + ["POSITIVE"] * 5)
    result = mcnemar_test(true, pred_a, pred_b)
    assert result["b"] == 5
    assert result["c"] == 5
    assert result["p_value"] == 1.0


def test_recommend_rollout_promotes_when_better_and_significant():
    prod = {"accuracy": 0.80}
    cand = {"accuracy": 0.95}
    mcnemar_result = {"b": 0, "c": 12, "p_value": 0.0005}
    assert recommend_rollout(prod, cand, mcnemar_result, alpha=0.05) == "PROMOTE"


def test_recommend_rollout_rejects_when_worse_and_significant():
    prod = {"accuracy": 0.95}
    cand = {"accuracy": 0.80}
    mcnemar_result = {"b": 12, "c": 0, "p_value": 0.0005}
    assert recommend_rollout(prod, cand, mcnemar_result, alpha=0.05) == "REJECT"


def test_recommend_rollout_holds_when_not_significant():
    prod = {"accuracy": 0.90}
    cand = {"accuracy": 0.95}
    mcnemar_result = {"b": 3, "c": 4, "p_value": 0.7}
    assert recommend_rollout(prod, cand, mcnemar_result, alpha=0.05) == "HOLD"


def test_end_to_end_scenario_recommends_promote():
    """На даних цього проєкту (150 офлайн + 12 переглянутих складних
    прикладів) кандидат v2 має бути рекомендований до розгортання."""
    from scripts.generate_eval_pool import (
        generate_candidate_predictions,
        generate_gold_labels,
        generate_production_batch,
        generate_reference_labeled,
    )

    reference = generate_reference_labeled()
    production = generate_production_batch()
    gold = generate_gold_labels(production)
    candidates = generate_candidate_predictions(reference, production)

    # у чергу ручної перевірки потрапляють РІВНО 12 найневпевненіших
    # прикладів (крок 3), а не весь продакшн-пакет — оновлений набір
    # це 150 офлайн + 12 переглянутих (як у методичці, крок 6).
    reviewed = select_uncertain_cases(production, n=12).merge(gold, on="id")
    updated = pd.concat(
        [reference[["id", "true_label", "predicted_label"]],
         reviewed[["id", "true_label", "predicted_label"]]],
        ignore_index=True,
    ).merge(candidates, on="id")

    prod_metrics = compute_metrics(updated["true_label"], updated["predicted_label"])
    cand_metrics = compute_metrics(updated["true_label"], updated["candidate_predicted_label"])
    mcnemar_result = mcnemar_test(
        updated["true_label"], updated["predicted_label"], updated["candidate_predicted_label"]
    )

    assert prod_metrics["accuracy"] == pytest.approx(150 / 162, abs=1e-4)
    assert cand_metrics["accuracy"] == 1.0
    assert recommend_rollout(prod_metrics, cand_metrics, mcnemar_result) == "PROMOTE"
