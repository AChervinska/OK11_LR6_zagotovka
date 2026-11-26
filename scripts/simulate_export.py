"""
Допоміжний скрипт: генерує ПРИКЛАД експорту Label Studio у форматі,
який реально видає Label Studio (розділ "Export" проєкту, формат JSON),
використовуючи приховані gold-мітки.

НАВІЩО ЦЕ ПОТРІБНО. Формат JSON-експорту Label Studio (вкладені
annotations -> result -> value.choices) не завжди очевидний з першого
погляду — цей файл дає приклад для розробки та самоперевірки
parse_label_studio_export() ДО того, як ви вручну розмітите чергу в
реальному Label Studio.

ВАЖЛИВО: цей файл (label_studio/example_export.json) — НЕ те саме, що
результат вашого власного розмічання. Для заліку роботи (крок 6)
використовується файл, який ВИ експортуєте зі свого запущеного
Label Studio після реального перегляду й розмітки черги
(label_studio/export.json чи шлях, вказаний параметром скрипту
recompute_metrics.py). Автоматична перевірка verify.sh використовує
саме цей приклад — вона перевіряє ЛОГІКУ вашого коду, а не факт, що ви
відкривали браузер.

Запуск:
    python scripts/simulate_export.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from app.config import Settings


def main() -> None:
    settings = Settings()
    data_dir = Path(settings.data_dir)
    ls_dir = Path(settings.label_studio_dir)

    tasks_path = ls_dir / "tasks.json"
    if not tasks_path.exists():
        raise SystemExit(
            "Немає label_studio/tasks.json — спершу запустіть "
            "python scripts/prepare_label_studio_tasks.py"
        )
    with open(tasks_path, encoding="utf-8") as f:
        tasks = json.load(f)

    gold = pd.read_csv(data_dir / "_gold_labels.csv").set_index("id")["true_label"]

    export = []
    for i, task in enumerate(tasks, start=1):
        task_id = task["data"]["id"]
        true_label = gold.loc[task_id]
        choice = "Positive" if true_label == "POSITIVE" else "Negative"
        export.append(
            {
                "id": i,
                "data": task["data"],
                "annotations": [
                    {
                        "id": 1000 + i,
                        "result": [
                            {
                                "value": {"choices": [choice]},
                                "from_name": "sentiment",
                                "to_name": "text",
                                "type": "choices",
                            }
                        ],
                    }
                ],
            }
        )

    out_path = ls_dir / "example_export.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(export, f, ensure_ascii=False, indent=2)

    print(f"Приклад експорту записано: {out_path} ({len(export)} розмічених задач)")


if __name__ == "__main__":
    main()
