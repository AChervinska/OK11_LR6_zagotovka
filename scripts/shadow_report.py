"""
Порівняння продакшн-моделі (v1) з тіньовою кандидатною моделлю (v2) на
оновленому розміченому наборі та рекомендація щодо canary rollout —
кроки 8-9 методички, поглиблений рівень.

Використовує mcnemar_test() і recommend_rollout() (app/shadow.py) —
ВАШУ реалізацію.

Запуск:
    python scripts/shadow_report.py                          # example_export.json (розробка)
    python scripts/shadow_report.py label_studio/export.json  # ваше реальне розмічання
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from app.config import Settings
from app.label_studio_io import parse_label_studio_export
from app.metrics import compute_metrics
from app.shadow import mcnemar_test, recommend_rollout


def main() -> None:
    settings = Settings()
    data_dir = Path(settings.data_dir)
    ls_dir = Path(settings.label_studio_dir)

    export_path = Path(sys.argv[1]) if len(sys.argv) > 1 else ls_dir / "example_export.json"
    if not export_path.exists():
        raise SystemExit(f"Не знайдено {export_path}. Див. підказку в recompute_metrics.py")

    reference = pd.read_csv(data_dir / "reference_labeled.csv")
    production = pd.read_csv(data_dir / "production_batch.csv")
    candidates = pd.read_csv(data_dir / "candidate_predictions.csv")

    human_labels = parse_label_studio_export(export_path)
    reviewed = production.merge(human_labels, on="id", how="inner").rename(
        columns={"human_label": "true_label"}
    )

    updated = pd.concat(
        [reference[["id", "true_label", "predicted_label"]],
         reviewed[["id", "true_label", "predicted_label"]]],
        ignore_index=True,
    ).merge(candidates, on="id", how="inner")

    production_metrics = compute_metrics(updated["true_label"], updated["predicted_label"])
    candidate_metrics = compute_metrics(updated["true_label"], updated["candidate_predicted_label"])
    mcnemar_result = mcnemar_test(
        updated["true_label"], updated["predicted_label"], updated["candidate_predicted_label"]
    )
    decision = recommend_rollout(
        production_metrics, candidate_metrics, mcnemar_result, alpha=settings.rollout_alpha
    )

    print(f"Порівняння на {mcnemar_result['b'] + mcnemar_result['c']} прикладах розбіжності "
          f"(з {len(updated)} загалом, з реальними мітками):")
    print()
    print(f"{'метрика':<12}{'продакшн (v1)':>16}{'кандидат (v2)':>16}")
    for key in ("accuracy", "precision", "recall", "f1"):
        print(f"{key:<12}{production_metrics[key]:>16.4f}{candidate_metrics[key]:>16.4f}")
    print()
    print(f"Тест Макнемара: b={mcnemar_result['b']}, c={mcnemar_result['c']}, "
          f"p-value={mcnemar_result['p_value']:.6f} (alpha={settings.rollout_alpha})")
    print()
    print(f"РІШЕННЯ: {decision}")


if __name__ == "__main__":
    main()
