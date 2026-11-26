"""
Перерахунок метрик моделі на оновленому (доповненому вручну
розміченими складними прикладами) наборі проти базового офлайн-набору
— крок 6 методички.

Використовує compute_metrics() (app/metrics.py) — ВАШУ реалізацію — і
parse_label_studio_export() (app/label_studio_io.py) — теж ВАШУ
реалізацію.

Запуск:
    python scripts/recompute_metrics.py                        # example_export.json (розробка)
    python scripts/recompute_metrics.py label_studio/export.json  # ваше реальне розмічання
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from app.config import Settings
from app.label_studio_io import parse_label_studio_export
from app.metrics import compute_metrics


def main() -> None:
    settings = Settings()
    data_dir = Path(settings.data_dir)
    ls_dir = Path(settings.label_studio_dir)

    export_path = Path(sys.argv[1]) if len(sys.argv) > 1 else ls_dir / "example_export.json"
    if not export_path.exists():
        raise SystemExit(
            f"Не знайдено {export_path}. Спершу розмітьте чергу в Label Studio й "
            f"експортуйте результат, або (для розробки) запустіть "
            f"python scripts/simulate_export.py"
        )

    reference = pd.read_csv(data_dir / "reference_labeled.csv")
    production = pd.read_csv(data_dir / "production_batch.csv")

    baseline_metrics = compute_metrics(reference["true_label"], reference["predicted_label"])

    human_labels = parse_label_studio_export(export_path)
    reviewed = production.merge(human_labels, on="id", how="inner")
    reviewed = reviewed.rename(columns={"human_label": "true_label"})

    updated = pd.concat(
        [reference[["id", "true_label", "predicted_label"]],
         reviewed[["id", "true_label", "predicted_label"]]],
        ignore_index=True,
    )
    updated_metrics = compute_metrics(updated["true_label"], updated["predicted_label"])

    print(f"Розмічено вручну: {len(reviewed)} з {len(production)} прикладів продакшн-пакета "
          f"(джерело: {export_path.name})")
    print()
    print(f"{'метрика':<12}{'офлайн (reference)':>20}{'оновлений набір':>20}")
    for key in ("accuracy", "precision", "recall", "f1"):
        print(f"{key:<12}{baseline_metrics[key]:>20.4f}{updated_metrics[key]:>20.4f}")
    print(f"{'n':<12}{baseline_metrics['n']:>20}{updated_metrics['n']:>20}")

    if updated["true_label"].ne(
        updated["predicted_label"]
    ).sum() > reference["true_label"].ne(reference["predicted_label"]).sum():
        print()
        print("Висновок: офлайн-метрика ПЕРЕОЦІНЮЄ реальну якість моделі — "
              "після додавання розмічених складних прикладів з експлуатації "
              "точність падає.")


if __name__ == "__main__":
    main()
