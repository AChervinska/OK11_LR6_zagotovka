"""
Перерахунок метрик якості на оновленому наборі — крок 6 методички.
"""

from __future__ import annotations

import pandas as pd


def compute_metrics(
    true_labels: pd.Series,
    predicted_labels: pd.Series,
    positive_label: str = "POSITIVE"
) -> dict:

    is_true_pos = true_labels == positive_label
    is_pred_pos = predicted_labels == positive_label

    tp = int((is_true_pos & is_pred_pos).sum())
    fp = int((~is_true_pos & is_pred_pos).sum())
    fn = int((is_true_pos & ~is_pred_pos).sum())
    tn = int((~is_true_pos & ~is_pred_pos).sum())

    n = tp + fp + fn + tn

    accuracy = (tp + tn) / n if n else 0.0

    precision = (
        tp / (tp + fp)
        if (tp + fp) else 0.0
    )

    recall = (
        tp / (tp + fn)
        if (tp + fn) else 0.0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) else 0.0
    )

    return {
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "n": n
    }
