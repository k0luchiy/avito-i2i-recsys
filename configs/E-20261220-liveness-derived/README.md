---
id: E-20261220-liveness-derived
hypothesis: H-053
status: planned          # planned | running | done | abandoned
owner: "koluchiy"
created: 2026-12-20
baseline: E-20261219-archive-retrieval-top100
decision: null          # accepted | rejected | inconclusive | null
val_ndcg: null          # NDCG@10 (заполняется инструментом/вручную после прогона)
recall_at_100: null     # Recall@100 кандидатогенерации, если применимо
delta: null
delta_ci95: null
---

# E-20261220-liveness-derived

## Гипотеза

`H-053`: производные признаки `derived_features="v5"` (взаимодействия и
within-query ранги liveness/short-activity признаков) поднимут OOF `NDCG@10`
на `T0=-96ч` относительно `H-047` (`0.172449`/`0.443980`), особенно на срезе
`target_in_history=no` (64% запросов, `NDCG@10=0.0216` в `docs/diagnostics.md`).

## Что меняется

- В `_add_derived_features` (`tools/evaluate_ranker.py`) добавлена версия `v5`
  (+21 признак, вычисляется из уже существующих liveness/short-activity колонок
  кэша, без пересборки пула):
  - конверсии/доли: `item_msgs_3h_per_view_3h`,
    `item_msgs_24h_per_view_24h`, `item_views_3h_share_24h`,
    `item_views_6h_share_24h`, `item_views_168h_share_all`;
  - уникальность/возвраты: `item_views_unique_ratio_24h/168h`,
    `item_msgs_unique_ratio_24h`, `item_return_views_24h`,
    `item_return_views_per_user_24h`;
  - относительные к anchor: `item_views_per_user_logratio_anchor_24h`,
    `item_msgs_per_user_logratio_anchor_24h`, `item_age_last_h_diff_anchor`,
    `item_msgs_age_last_h_diff_anchor`;
  - within-query: `item_msgs_age_last_rank_pct_q`,
    `item_views_3h_rank_pct_q`, `item_views_24h_rank_pct_q`,
    `item_views_accel_3_24_diff_qmean`,
    `item_views_accel_24_168_diff_qmean`,
    `item_msgs_age_last_diff_qmean`, `item_live_rank_pct_q`.
- Пул/источники/модели/гиперпараметры/веса/фолды — как в `H-047`
  (`E-20261219-archive-retrieval-top100`, single-cutoff `T0=-96ч`).

## Критерий успеха (до запуска)

- 0 нарушений ограничений выдачи;
- OOF `NDCG@10` на `T0=-96ч` выше `0.172449` (`H-047`), нижняя граница 95% CI
  парной разности > 0;
- `Recall@100` не ниже `0.443980` (пул не меняется);
- положительный/неотрицательный эффект на срезе `target_in_history=no`.

## Результаты

<!-- results:start -->
_Результаты появятся после запуска._
<!-- results:end -->

## Выводы и решение

Заполняется после прогона: что получилось, какой вывод, `decision`.
