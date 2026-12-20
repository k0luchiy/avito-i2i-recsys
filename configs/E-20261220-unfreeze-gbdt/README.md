---
id: E-20261220-unfreeze-gbdt
hypothesis: H-056
status: planned          # planned | running | done | abandoned
owner: "koluchiy"
created: 2026-12-20
baseline: E-20261219-multicutoff-top150
decision: null          # accepted | rejected | inconclusive | null
val_ndcg: null          # NDCG@10 (заполняется инструментом/вручную после прогона)
recall_at_100: null     # Recall@100 кандидатогенерации, если применимо
delta: null
delta_ci95: null
---

# E-20261220-unfreeze-gbdt

## Гипотеза

`H-056`: гиперпараметры моделей и состав ансамбля заморожены с `H-017/H-031`
(250 деревьев, `lr=0.04/0.05`, 3 модели без `cat_binary`), хотя выборка выросла
до 5,8 млн строк × 161 признак, а `lgb_binary` стал лучшей одиночной моделью.
Увеличение числа деревьев до 1000 при меньшем `lr`, более глубокие деревья
(`num_leaves=127`/`depth=7`) и возврат `cat_binary` в равновесный z-score бленд
должны поднять OOF `NDCG@10` на `H-048`-пуле.

## Что меняется

- `ranker.models`: 4 модели вместо 3 (`lgb_lambdarank`, `lgb_binary`,
  `cat_yetirank`, `cat_binary`), `num_boost_round=1000`,
  `learning_rate=0.03`, LightGBM `num_leaves=127`, `min_child_samples=30`,
  CatBoost `depth=7`;
- `ranker.blend`: равновесный z-score `[1, 1, 1, 1]`;
- пул/признаки/фолды/`max_neg=50` — как в `H-048` (multi-cutoff `-168…-96ч`).

## Критерий успеха (до запуска)

- 0 нарушений ограничений выдачи;
- OOF `NDCG@10` на `T0=-96ч` выше `0.176040` (`H-048`) с нижней границей 95% CI
  парной разности > 0;
- `Recall@100` не ниже `0.444711` в пределах шума;
- дополнительно фиксируются метрики каждой из 4 моделей и срез
  `target_in_history=no`.

## Результаты

<!-- results:start -->
_Результаты появятся после запуска._
<!-- results:end -->

## Выводы и решение

Заполняется после прогона: что получилось, какой вывод, `decision`.
