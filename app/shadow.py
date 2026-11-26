"""
Порівняння продакшн-моделі з тіньовою (shadow) кандидатною версією та
рішення про canary rollout — кроки 8-9 методички, поглиблений рівень.
"""

from __future__ import annotations

import pandas as pd
from scipy import stats


def mcnemar_test(
    y_true: pd.Series,
    y_pred_a: pd.Series,
    y_pred_b: pd.Series
) -> dict:

    is_correct_a = y_true == y_pred_a
    is_correct_b = y_true == y_pred_b

    b = int((is_correct_a & ~is_correct_b).sum())
    c = int((~is_correct_a & is_correct_b).sum())

    if b + c == 0:
        return {
            "b": 0,
            "c": 0,
            "p_value": 1.0
        }

    p_value = stats.binomtest(
        min(b, c),
        n=b + c,
        p=0.5,
        alternative="two-sided"
    ).pvalue

    return {
        "b": b,
        "c": c,
        "p_value": float(p_value)
    }


def recommend_rollout(
    production_metrics: dict,
    candidate_metrics: dict,
    mcnemar_result: dict,
    alpha: float = 0.05
) -> str:

    if mcnemar_result["p_value"] >= alpha:
        return "HOLD"

    if candidate_metrics["accuracy"] > production_metrics["accuracy"]:
        return "PROMOTE"

    if candidate_metrics["accuracy"] < production_metrics["accuracy"]:
        return "REJECT"

    return "HOLD"
