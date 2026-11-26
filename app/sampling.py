"""
Активне навчання: відбір прикладів для черги ручної перевірки —
крок 3 методички.
"""

from __future__ import annotations

import pandas as pd


def select_uncertain_cases(
    df: pd.DataFrame,
    n: int,
    confidence_col: str = "confidence"
) -> pd.DataFrame:
    n = min(n, len(df))

    return (
        df.sort_values(
            by=confidence_col,
            ascending=True
        )
        .head(n)
        .reset_index(drop=True)
    )
