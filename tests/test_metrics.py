"""Тести app/metrics.py — крок 6."""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.metrics import compute_metrics
from scripts.generate_eval_pool import generate_reference_labeled


def test_perfect_predictions_give_all_ones():
    true = pd.Series(["POSITIVE", "NEGATIVE", "POSITIVE", "NEGATIVE"])
    pred = pd.Series(["POSITIVE", "NEGATIVE", "POSITIVE", "NEGATIVE"])
    result = compute_metrics(true, pred)
    assert result["accuracy"] == 1.0
    assert result["precision"] == 1.0
    assert result["recall"] == 1.0
    assert result["f1"] == 1.0
    assert result["n"] == 4


def test_all_wrong_predictions_give_zero_accuracy():
    true = pd.Series(["POSITIVE", "NEGATIVE"])
    pred = pd.Series(["NEGATIVE", "POSITIVE"])
    result = compute_metrics(true, pred)
    assert result["accuracy"] == 0.0
    assert result["precision"] == 0.0
    assert result["recall"] == 0.0


def test_known_confusion_matrix():
    # TP=2, FP=1, FN=1, TN=2 -> accuracy=4/6, precision=2/3, recall=2/3
    true = pd.Series(["POSITIVE", "POSITIVE", "POSITIVE", "NEGATIVE", "NEGATIVE", "NEGATIVE"])
    pred = pd.Series(["POSITIVE", "POSITIVE", "NEGATIVE", "POSITIVE", "NEGATIVE", "NEGATIVE"])
    result = compute_metrics(true, pred)
    assert result["accuracy"] == round(4 / 6, 4)
    assert result["precision"] == round(2 / 3, 4)
    assert result["recall"] == round(2 / 3, 4)


def test_no_positive_predictions_precision_is_zero_not_error():
    true = pd.Series(["POSITIVE", "NEGATIVE"])
    pred = pd.Series(["NEGATIVE", "NEGATIVE"])
    result = compute_metrics(true, pred)
    assert result["precision"] == 0.0
    assert result["recall"] == 0.0
    assert result["f1"] == 0.0


def test_reference_labeled_pool_has_perfect_offline_accuracy():
    """Властивість набору даних (підрозділ 3.1 методички): офлайн-тест
    свідомо не містить заперечень, тому модель на ньому — 100% точна."""
    reference = generate_reference_labeled()
    result = compute_metrics(reference["true_label"], reference["predicted_label"])
    assert result["accuracy"] == 1.0
    assert result["n"] == 150
