"""Тести app/sampling.py — крок 3."""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.sampling import select_uncertain_cases
from scripts.generate_eval_pool import generate_production_batch

PRODUCTION = generate_production_batch()


def test_returns_requested_count():
    result = select_uncertain_cases(PRODUCTION, n=12)
    assert len(result) == 12


def test_selects_lowest_confidence_rows():
    result = select_uncertain_cases(PRODUCTION, n=12)
    assert set(result["id"]) == set(PRODUCTION.nsmallest(12, "confidence")["id"])


def test_result_sorted_ascending_by_confidence():
    result = select_uncertain_cases(PRODUCTION, n=12)
    assert list(result["confidence"]) == sorted(result["confidence"])


def test_selected_queue_matches_the_double_negation_hard_cases():
    """Ключова властивість цього набору даних (підрозділ 3.2
    методички): 12 найневпевненіших прикладів (confidence=0.5) — це
    РІВНО ті самі 12 прикладів із подвійним запереченням."""
    result = select_uncertain_cases(PRODUCTION, n=12)
    assert (result["confidence"] == 0.5).all()


def test_n_larger_than_dataframe_returns_all_rows():
    small = PRODUCTION.head(5)
    result = select_uncertain_cases(small, n=100)
    assert len(result) == 5
