"""
Відбір найневпевненіших прикладів із продакшн-пакета і вивантаження їх
у формат задач Label Studio — крок 3-4.

Використовує select_uncertain_cases() (app/sampling.py) — ВАШУ
реалізацію; побудова JSON — build_label_studio_tasks() (готово).

Запуск:
    python scripts/prepare_label_studio_tasks.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from app.config import Settings
from app.label_studio_io import build_label_studio_tasks
from app.sampling import select_uncertain_cases


def main() -> None:
    settings = Settings()
    data_dir = Path(settings.data_dir)
    ls_dir = Path(settings.label_studio_dir)
    ls_dir.mkdir(exist_ok=True)

    production = pd.read_csv(data_dir / "production_batch.csv")
    queue = select_uncertain_cases(production, n=settings.review_queue_size)

    tasks = build_label_studio_tasks(queue)
    out_path = ls_dir / "tasks.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(tasks, f, ensure_ascii=False, indent=2)

    print(f"Відібрано {len(queue)} з {len(production)} прикладів у чергу ручної перевірки.")
    print(f"Задачі для імпорту в Label Studio: {out_path}")
    print()
    print(queue[["id", "text", "predicted_label", "confidence"]].to_string(index=False))


if __name__ == "__main__":
    main()
