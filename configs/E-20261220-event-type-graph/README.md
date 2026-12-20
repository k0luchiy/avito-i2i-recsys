---
id: E-20261220-event-type-graph
hypothesis: H-054
status: planned          # planned | running | done | abandoned
owner: "koluchiy"
created: 2026-12-20
baseline: E-20261220-independent-extra-sources
decision: null          # accepted | rejected | inconclusive | null
val_ndcg: null          # NDCG@10 (заполняется инструментом/вручную после прогона)
recall_at_100: null     # Recall@100 кандидатогенерации, если применимо
delta: null
delta_ci95: null
---

# E-20261220-event-type-graph

## Гипотеза

`H-054`: разбиение `co_weight` на конверсионно-осмысленные компоненты
`co_msg_weight` / `co_fav_weight` / `co_view_weight` для `anchor_i2i` и
`short24`-графа (+ `exp_max_co_weight`, `exp_max_co_weight24`) даст ранкеру
отдельные признаки намерения и поднимет `NDCG@10` на срезе
`target_in_history=no` относительно `H-051` без потери `Recall@100`.

## Что меняется

- `src/avito_i2i/snapshots/i2i.py` и `raw_graph.py`: опциональный
  `event_type_features=True` добавляет к рёбрам `co_msg_weight`,
  `co_fav_weight`, `co_view_weight` (сумма равна `co_weight`); intent-пары с
  `first_text_message` и `favorite` больше не смешиваются с view-view.
- `candidates/expansion.py`: в таблицу expansion добавлен `exp_max_co_weight`
  (максимальный `co_weight` ребра по seed-ам) — ранее был только `exp_max_cnt`.
- `tools/evaluate_ranker.py`: признаки `i2i_co_msg_weight/fav/view`,
  `i2i_co_msg_weight_24h/fav/view_24h`, `exp_max_co_weight(24)` попадают в
  `feature_cols`; `anchor_i2i`/`extra_short_graph` конфиг включает
  `event_type_features=True`.
- Пул/источники/признаки/модели/фолды — как в `H-051`, плюс новые колонки;
  требует пересборки кэша (включая early cutoffs для multi-cutoff обучения).

## Критерий успеха (до запуска)

- 0 нарушений ограничений выдачи;
- OOF `NDCG@10` на `T0=-96ч` выше `E-20261220-independent-extra-sources`
  (`H-051`, после его прогона) с нижней границей 95% CI парной разности > 0;
- улучшение (или отсутствие деградации) на срезе `target_in_history=no`;
  `Recall@100` не ниже baseline.

## Результаты

<!-- results:start -->
_Результаты появятся после запуска._
<!-- results:end -->

## Выводы и решение

Заполняется после прогона: что получилось, какой вывод, `decision`.
