"""
Генерація синтетичного пулу для оцінювання в експлуатації: базовий
(reference) розмічений набір, "продакшн" пакет нових запитів БЕЗ міток
(як у реальній експлуатації) та тіньові (shadow) передбачення
кандидатної версії моделі (для поглибленого рівня, крок 8-9).

Сценарій: сервіс /predict із ЛР1 класифікує короткі відгуки як
POSITIVE/NEGATIVE. Модель v1 (та, що зараз в проді) рахує тональність
підрахунком "полярних" слів — і має відомий дефект: вона НЕ вміє
обробляти заперечення ("не"), а просто ОБНУЛЯЄ вплив слова після "не"
замість того, щоб інвертувати його знак. Речення виду "зовсім не
жахливий" (= насправді позитивний відгук) через цей дефект отримують
сумарний бал 0 → впевненість модель ho 0.5 (найнижча можлива) і
помилкове передбачення NEGATIVE.

Це НЕ випадковість, а навмисна конструкція: приклади з подвійним
запереченням — єдині в усьому наборі, чия впевненість дорівнює точно
0.5, тому найневпевненіші приклади (ті, що відбере select_uncertain_cases,
крок 3) за побудовою точно збігаються з прикладами, де модель насправді
ПОМИЛЯЄТЬСЯ. Це навмисне спрощення для навчальної
роботи: у реальній експлуатації невпевненість і помилковість
збігаються не завжди (пункт 3.7 методички), але для першого знайомства
з human-in-the-loop-циклом чистий, детермінований збіг є педагогічно
кориснішим.

Модель-кандидат v2 (для поглибленого рівня) виправляє саме цей дефект:
"не" перед негативним словом інвертує знак (а не обнуляє його) — і тому
правильно класифікує усі 12 складних випадків, НЕ змінюючи жодного
передбачення на прямолінійних (без заперечення) прикладах.

Цей скрипт ГОТОВИЙ (не редагувати) — мета роботи не в генерації даних,
а в побудові навколо них циклу human-in-the-loop і shadow deployment.
Запуск:
    python scripts/generate_eval_pool.py
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

POS_WORDS = [
    "чудовий", "прекрасний", "якісний", "зручний", "надійний",
    "приємний", "стабільний", "швидкий", "акуратний", "довговічний",
    "практичний", "привітний",
]
NEG_WORDS = [
    "жахливий", "поламаний", "незручний", "ненадійний", "неприємний",
    "нестабільний", "повільний", "неакуратний", "недовговічний", "бракований",
    "розчаровує", "непридатний",
]

POS_TEMPLATES = [
    "Товар {a} і {b}, дуже задоволений покупкою.",
    "Сервіс {a}, а якість {b} — рекомендую всім.",
    "Все {a}: і доставка, і {b} товару.",
    "Дуже {a} досвід, {b} результат в підсумку.",
]
NEG_TEMPLATES = [
    "Товар {a} і {b}, дуже розчарований покупкою.",
    "Сервіс {a}, а якість {b} — не рекомендую нікому.",
    "Все {a}: і доставка, і {b} товару.",
    "Дуже {a} досвід, {b} результат в підсумку.",
]
HARD_TEMPLATES = [
    "Це зовсім не {neg}, навпаки — приємно здивований.",
    "Чесно кажучи, зовсім не {neg} варіант, буду брати ще.",
    "Всупереч відгукам, зовсім не {neg}, задоволений результатом.",
]


def _score(text: str) -> int:
    """Бал наївної моделі v1: +1/-1 за кожне полярне слово; слово ПІСЛЯ
    "не" ОБНУЛЯЄТЬСЯ (дефект — не інвертується, а просто ігнорується)."""
    tokens = [t.strip(",.:—–-").lower() for t in text.split()]
    score = 0
    negate_next = False
    for tok in tokens:
        if tok == "не":
            negate_next = True
            continue
        if tok in POS_WORDS:
            score += 0 if negate_next else 1
        elif tok in NEG_WORDS:
            score -= 0 if negate_next else 1
        negate_next = False
    return score


def _score_v2(text: str) -> int:
    """Бал моделі-кандидата v2: та сама логіка, але "не" ІНВЕРТУЄ знак
    наступного полярного слова замість того, щоб його обнуляти."""
    tokens = [t.strip(",.:—–-").lower() for t in text.split()]
    score = 0
    negate_next = False
    for tok in tokens:
        if tok == "не":
            negate_next = True
            continue
        if tok in POS_WORDS:
            score += -1 if negate_next else 1
        elif tok in NEG_WORDS:
            score += 1 if negate_next else -1
        negate_next = False
    return score


def _label_and_confidence(score: int, settings_positive: str, settings_negative: str) -> tuple[str, float]:
    label = settings_positive if score > 0 else settings_negative
    confidence = 1.0 / (1.0 + pow(2.718281828, -abs(score)))
    return label, round(confidence, 4)


def generate_reference_labeled() -> pd.DataFrame:
    """Офлайн-тестовий набір (id 1..150) — той, на якому модель була
    формально атестована перед розгортанням. Свідомо БЕЗ заперечень —
    саме тому офлайн-метрика на ньому не викриває дефект моделі
    (підрозділ 3.1 методички)."""
    rows = []
    idx = 1
    for i in range(75):
        a, b = POS_WORDS[i % 12], POS_WORDS[(i + 5) % 12]
        text = POS_TEMPLATES[i % 4].format(a=a, b=b)
        score = _score(text)
        label, conf = _label_and_confidence(score, "POSITIVE", "NEGATIVE")
        rows.append({"id": idx, "text": text, "true_label": "POSITIVE",
                      "predicted_label": label, "confidence": conf})
        idx += 1
    for i in range(75):
        a, b = NEG_WORDS[i % 12], NEG_WORDS[(i + 5) % 12]
        text = NEG_TEMPLATES[i % 4].format(a=a, b=b)
        score = _score(text)
        label, conf = _label_and_confidence(score, "POSITIVE", "NEGATIVE")
        rows.append({"id": idx, "text": text, "true_label": "NEGATIVE",
                      "predicted_label": label, "confidence": conf})
        idx += 1
    return pd.DataFrame(rows)


def generate_production_batch() -> pd.DataFrame:
    """"Продакшн" пакет (id 5001..5060) — БЕЗ true_label (як у реальній
    експлуатації: правильні відповіді ще невідомі). 48 прямолінійних
    прикладів + 12 складних (подвійне заперечення)."""
    rows = []
    idx = 5001
    for i in range(24):
        a, b = POS_WORDS[(i + 2) % 12], POS_WORDS[(i + 8) % 12]
        text = POS_TEMPLATES[(i + 1) % 4].format(a=a, b=b)
        score = _score(text)
        label, conf = _label_and_confidence(score, "POSITIVE", "NEGATIVE")
        rows.append({"id": idx, "text": text, "predicted_label": label, "confidence": conf})
        idx += 1
    for i in range(24):
        a, b = NEG_WORDS[(i + 2) % 12], NEG_WORDS[(i + 8) % 12]
        text = NEG_TEMPLATES[(i + 1) % 4].format(a=a, b=b)
        score = _score(text)
        label, conf = _label_and_confidence(score, "POSITIVE", "NEGATIVE")
        rows.append({"id": idx, "text": text, "predicted_label": label, "confidence": conf})
        idx += 1
    for i in range(12):
        neg = NEG_WORDS[i]
        text = HARD_TEMPLATES[i % 3].format(neg=neg)
        score = _score(text)
        label, conf = _label_and_confidence(score, "POSITIVE", "NEGATIVE")
        rows.append({"id": idx, "text": text, "predicted_label": label, "confidence": conf})
        idx += 1
    return pd.DataFrame(rows)


def generate_gold_labels(production_batch: pd.DataFrame) -> pd.DataFrame:
    """ПРИХОВАНІ істинні мітки для production_batch. НЕ використовувати
    напряму в пайплайні оцінювання — лише через реальне розмічання в
    Label Studio (інакше вся вправа з human-in-the-loop втрачає сенс).
    Використовується лише для (1) допоміжного прикладу експорту
    (scripts/simulate_export.py) і (2) наскрізної перевірки verify.sh."""
    gold = []
    for row in production_batch.itertuples():
        if row.id >= 5001 + 48:  # останні 12 id — складні (подвійне заперечення)
            gold.append({"id": row.id, "true_label": "POSITIVE"})
        else:
            # прямолінійні приклади: істинна мітка збігається з тим,
            # що фактично закладено в шаблон (POSITIVE для перших 24,
            # NEGATIVE для наступних 24 в порядку генерації)
            offset = row.id - 5001
            gold.append({"id": row.id, "true_label": "POSITIVE" if offset < 24 else "NEGATIVE"})
    return pd.DataFrame(gold)


def generate_candidate_predictions(reference: pd.DataFrame, production: pd.DataFrame) -> pd.DataFrame:
    """Тіньові передбачення моделі-кандидата v2 — паралельно і на
    офлайн-наборі (бектест), і на продакшн-трафіку (справжній shadow
    deployment: рахується, але НЕ віддається користувачам)."""
    rows = []
    for row in pd.concat([reference[["id", "text"]], production[["id", "text"]]]).itertuples():
        score = _score_v2(row.text)
        label, conf = _label_and_confidence(score, "POSITIVE", "NEGATIVE")
        rows.append({"id": row.id, "candidate_predicted_label": label, "candidate_confidence": conf})
    return pd.DataFrame(rows)


def main() -> None:
    DATA_DIR.mkdir(exist_ok=True)

    reference = generate_reference_labeled()
    reference.to_csv(DATA_DIR / "reference_labeled.csv", index=False)
    print(f"reference_labeled.csv: {len(reference)} записів")

    production = generate_production_batch()
    production.to_csv(DATA_DIR / "production_batch.csv", index=False)
    print(f"production_batch.csv: {len(production)} записів (БЕЗ міток)")

    gold = generate_gold_labels(production)
    gold_path = DATA_DIR / "_gold_labels.csv"
    gold.to_csv(gold_path, index=False)
    print(f"{gold_path.name}: {len(gold)} записів "
          f"(ПРИХОВАНО — не використовувати напряму, лише через Label Studio)")

    candidates = generate_candidate_predictions(reference, production)
    candidates.to_csv(DATA_DIR / "candidate_predictions.csv", index=False)
    print(f"candidate_predictions.csv: {len(candidates)} записів (тіньова модель v2)")


if __name__ == "__main__":
    main()
