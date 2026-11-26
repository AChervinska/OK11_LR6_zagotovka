# ЛР6 · Оцінювання моделей в експлуатації та human-in-the-loop

Повний текст інструкції — у файлі `OK11_LR6_Metodychni_vkazivky.docx`. Цей
README — лише технічна навігація.

Наскрізний сюжет: сервіс з ЛР1 (класифікатор тональності
POSITIVE/NEGATIVE) працює в проді. Логи показують: частина передбачень
має низьку впевненість — саме такі приклади варто перевірити людині,
перш ніж довіряти офлайн-метриці моделі.

Два рівні:

- **Базовий (обов'язковий)** — кроки 1-6: генерація даних, відбір
  невпевнених прикладів (active learning), розмітка в Label Studio,
  перерахунок метрик на оновленому наборі.
- **Поглиблений (додатково)** — кроки 7-9: тіньова (shadow) кандидатна
  модель, точний тест Макнемара, рекомендація canary rollout.

## Структура

```
app/
  config.py            — готові налаштування (не редагувати)
  sampling.py           — TODO: select_uncertain_cases() (крок 3)
  label_studio_io.py     — TODO: parse_label_studio_export() (крок 5);
                             build_label_studio_tasks() готово
  metrics.py               — TODO: compute_metrics() (крок 6)
  shadow.py                  — TODO: mcnemar_test(), recommend_rollout() (кроки 8-9)
scripts/
  generate_eval_pool.py         — готовий, генерує data/*.csv (не редагувати)
  prepare_label_studio_tasks.py   — готовий CLI, використовує ВАШ select_uncertain_cases()
  simulate_export.py               — готовий, приклад експорту для розробки (НЕ залік)
  recompute_metrics.py               — готовий CLI, використовує ВАШ parse_label_studio_export()/compute_metrics()
  shadow_report.py                     — готовий CLI (поглиблений рівень)
label_studio/
  labeling_config.xml   — конфігурація інтерфейсу розмітки
tests/                    — усі готові, не редагувати
requirements.txt
pytest.ini
verify.sh
```

## Передумови

```bash
pip install -r requirements.txt
```

Label Studio — окремий застосунок (не Python-бібліотека нашого коду),
встановлення описано в методичці, крок 4: `pip install label-studio`
або Docker.

## Порядок виконання

1. `python scripts/generate_eval_pool.py` — згенерувати дані.
2. Ознайомитись зі структурою (`production_batch.csv` навмисно БЕЗ міток).
3. Реалізувати `select_uncertain_cases()`.
4. Встановити Label Studio, створити проєкт з `label_studio/labeling_config.xml`,
   `python scripts/prepare_label_studio_tasks.py`, імпортувати `label_studio/tasks.json`.
5. Розмітити чергу (12 прикладів) вручну, експортувати в `label_studio/export.json`.
   Реалізувати `parse_label_studio_export()`.
6. Реалізувати `compute_metrics()`, `python scripts/recompute_metrics.py label_studio/export.json`.

Поглиблений рівень:

7. Обговорення меж підходу (без нового коду).
8. Реалізувати `mcnemar_test()`.
9. Реалізувати `recommend_rollout()`, `python scripts/shadow_report.py label_studio/export.json`.

## Важливо

`bash verify.sh` (і `label_studio/example_export.json`, який генерує
`scripts/simulate_export.py`) перевіряє ЛОГІКУ вашого коду на
синтетичному прикладі — це НЕ замінює реальний факт розмічання черги в
Label Studio, який потрібен для заліку роботи (звіт повинен містити
скріншот вашого власного проєкту Label Studio з розміченими задачами).
