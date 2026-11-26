"""Тести app/label_studio_io.py — кроки 4-5."""

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.label_studio_io import build_label_studio_tasks, parse_label_studio_export

SAMPLE_DF = pd.DataFrame(
    [
        {"id": 5049, "text": "Це зовсім не жахливий товар.", "predicted_label": "NEGATIVE", "confidence": 0.5},
        {"id": 5050, "text": "Товар чудовий.", "predicted_label": "POSITIVE", "confidence": 0.88},
    ]
)

SAMPLE_EXPORT = [
    {
        "id": 1,
        "data": {"id": 5049, "text": "Це зовсім не жахливий товар.",
                  "predicted_label": "NEGATIVE", "confidence": 0.5},
        "annotations": [
            {"id": 1001, "result": [
                {"value": {"choices": ["Positive"]}, "from_name": "sentiment",
                 "to_name": "text", "type": "choices"}
            ]}
        ],
    },
    {
        "id": 2,
        "data": {"id": 5050, "text": "Товар чудовий.",
                  "predicted_label": "POSITIVE", "confidence": 0.88},
        "annotations": [
            {"id": 1002, "result": [
                {"value": {"choices": ["Positive"]}, "from_name": "sentiment",
                 "to_name": "text", "type": "choices"}
            ]}
        ],
    },
    {
        # завдання ще НЕ розмічене (annotations порожній) — має бути пропущене
        "id": 3,
        "data": {"id": 5051, "text": "Незручний та повільний сервіс.",
                  "predicted_label": "NEGATIVE", "confidence": 0.88},
        "annotations": [],
    },
]


def test_build_label_studio_tasks_shape():
    tasks = build_label_studio_tasks(SAMPLE_DF)
    assert len(tasks) == 2
    assert tasks[0]["data"]["id"] == 5049
    assert tasks[0]["data"]["text"] == "Це зовсім не жахливий товар."
    assert tasks[0]["data"]["predicted_label"] == "NEGATIVE"


def test_parse_label_studio_export_extracts_labels(tmp_path):
    export_path = tmp_path / "export.json"
    with open(export_path, "w", encoding="utf-8") as f:
        json.dump(SAMPLE_EXPORT, f, ensure_ascii=False)

    result = parse_label_studio_export(export_path)

    assert set(result.columns) == {"id", "human_label"}
    assert len(result) == 2  # третє завдання (без анотації) пропущене
    labels = dict(zip(result["id"], result["human_label"]))
    assert labels[5049] == "POSITIVE"
    assert labels[5050] == "POSITIVE"


def test_parse_label_studio_export_normalizes_negative(tmp_path):
    export = [
        {
            "id": 1,
            "data": {"id": 5051, "text": "..."},
            "annotations": [
                {"result": [{"value": {"choices": ["Negative"]}, "from_name": "sentiment",
                              "to_name": "text", "type": "choices"}]}
            ],
        }
    ]
    export_path = tmp_path / "export.json"
    with open(export_path, "w", encoding="utf-8") as f:
        json.dump(export, f, ensure_ascii=False)

    result = parse_label_studio_export(export_path)
    assert result.iloc[0]["human_label"] == "NEGATIVE"


def test_parse_label_studio_export_empty_list(tmp_path):
    export_path = tmp_path / "export.json"
    with open(export_path, "w", encoding="utf-8") as f:
        json.dump([], f)

    result = parse_label_studio_export(export_path)
    assert len(result) == 0
    assert list(result.columns) == ["id", "human_label"]
