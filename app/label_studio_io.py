"""
Перетворення даних у формат Label Studio і назад — кроки 4-5 методички.
Формат JSON відповідає офіційній документації Label Studio для контролу
Choices (https://labelstud.io/tags/choices) і узгоджений із
label_studio/labeling_config.xml цього проєкту.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def build_label_studio_tasks(df: pd.DataFrame) -> list[dict]:
    """Готово (не редагувати) — тривіальне перетворення рядків
    production_batch (id, text, predicted_label, confidence) у формат
    імпорту задач Label Studio. Кожне поле в "data" стає доступним у
    labeling_config.xml через $text (та за бажання $predicted_label,
    $confidence — підрозділ 3.5 методички)."""
    return [
        {
            "data": {
                "id": int(row.id),
                "text": row.text,
                "predicted_label": row.predicted_label,
                "confidence": round(float(row.confidence), 3),
            }
        }
        for row in df.itertuples()
    ]


def parse_label_studio_export(path: str | Path) -> pd.DataFrame:
    with open(path, encoding="utf-8") as f:
        tasks = json.load(f)

    rows = []

    for task in tasks:
        annotations = task.get("annotations") or []

        if not annotations:
            continue

        result = annotations[0].get("result") or []

        if not result:
            continue

        choice = result[0]["value"]["choices"][0]

        rows.append({
            "id": task["data"]["id"],
            "human_label": choice.upper()
        })

    return pd.DataFrame(
        rows,
        columns=["id", "human_label"]
    )
