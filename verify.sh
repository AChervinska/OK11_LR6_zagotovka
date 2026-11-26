#!/usr/bin/env bash
# Наскрізна перевірка ЛР6. Запускати з кореня репозиторію.
#
# Використання:
#   bash verify.sh            # базовий рівень
#   bash verify.sh advanced   # додатково перевіряє shadow-порівняння

set -euo pipefail
FAILED=0
pass() { echo "OK: $1"; }
fail() { echo "FAIL: $1"; FAILED=1; }

echo "== Генерація даних =="
python scripts/generate_eval_pool.py

echo "== Тести (базовий рівень) =="
if pytest -m "not advanced" -v; then pass "базові тести"; else fail "базові тести"; fi

echo "== Відбір черги ручної перевірки і приклад експорту =="
python scripts/prepare_label_studio_tasks.py
python scripts/simulate_export.py

echo "== Перерахунок метрик на прикладі експорту =="
if python scripts/recompute_metrics.py label_studio/example_export.json | grep -q "0.9259"; then
    pass "перерахунок метрик відповідає очікуваним числам"
else
    fail "перерахунок метрик дав неочікувані числа"
fi

if [ "${1:-}" = "advanced" ]; then
    echo "== Тести (поглиблений рівень) =="
    if pytest -m advanced -v; then pass "поглиблені тести"; else fail "поглиблені тести"; fi

    echo "== Shadow-звіт на прикладі експорту =="
    if python scripts/shadow_report.py label_studio/example_export.json | grep -q "РІШЕННЯ: PROMOTE"; then
        pass "shadow-звіт рекомендує PROMOTE, як і очікувалось"
    else
        fail "shadow-звіт дав неочікувану рекомендацію"
    fi
fi

echo ""
echo "Нагадування: bash verify.sh перевіряє ЛОГІКУ вашого коду на прикладі"
echo "example_export.json. Для заліку роботи (крок 6-9) потрібен ще й реальний"
echo "export.json, отриманий після того, як ви самі розмітили чергу в"
echo "запущеному Label Studio — це НЕ перевіряється автоматично."

if [ "$FAILED" -eq 0 ]; then
    echo ""
    echo "УСІ АВТОМАТИЧНІ ПЕРЕВІРКИ ПРОЙДЕНО"
    exit 0
else
    echo ""
    echo "Є ПОМИЛКИ — див. FAIL вище"
    exit 1
fi
