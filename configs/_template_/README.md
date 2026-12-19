---
id: E-YYYYMMDD-slug
hypothesis: H-XXX
status: planned          # planned | running | done | abandoned
owner: ""
created: YYYY-MM-DD
baseline: null
decision: null          # accepted | rejected | inconclusive | null
val_ndcg: null          # NDCG@10 (заполняется инструментом/вручную после прогона)
recall_at_100: null     # Recall@100 кандидатогенерации, если применимо
delta: null
delta_ci95: null
---

# E-YYYYMMDD-slug

## Гипотеза

Кратко: какую гипотезу `H-XXX` проверяет эксперимент.

## Что меняется

- Что именно отличается от baseline/родительского эксперимента.
- Используемые снапшоты/признаки/источники кандидатов.

## Критерий успеха (до запуска)

- Метрика, порог/направление эффекта, baseline.
- Требование к 95% CI парного бутстрепа.
- Ожидаемое поведение на ключевых срезах.

## Результаты

<!-- results:start -->
_Результаты появятся после запуска._
<!-- results:end -->

## Выводы и решение

Заполняется после прогона: что получилось, какой вывод, `decision`.
