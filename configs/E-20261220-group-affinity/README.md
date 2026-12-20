---
id: E-20261220-group-affinity
hypothesis: H-057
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

# E-20261220-group-affinity

## Гипотеза

`H-057`: гео-признаки пользователя (`user_loc_views/favs/msgs/share/fav_share/
msg_share/has_fav`) и размеры групп каталога (`mc_reg_pool_size`,
`mc_reg_loc_pool_size`, `loc_share_in_reg`) добавят сигнал для среза
`target_in_history=no` и холодных/не-исторических кандидатов, связанный с
районом пользователя внутри `(microcat_id, region_id)`, поверх `H-051`.

## Что меняется

- Новый модуль `src/avito_i2i/features/group_affinity.py`:
  - `build_user_location_affinity`: причинные агрегаты событий пользователя
    (`view/favorite/first_text_message` до `anchor_view_offset_us`, кроме
    anchor, в том же `(microcat_id, region_id)`) по локациям;
  - `build_catalog_group_stats`: размер пула группы/локации и
    `loc_share_in_reg` из `catalog.parquet`.
- `tools/evaluate_ranker.py`: флаг `ranker.group_affinity_features=true`
  добавляет 11 признаков (`user_loc_*`, `mc_reg_*`, `loc_share_in_reg`) и
  join по `cand_location_id`; подпись кэша учитывает флаг.
- Пул/источники/модели/фолды/веса — как в `H-051`.

## Критерий успеха (до запуска)

- 0 нарушений ограничений выдачи;
- OOF `NDCG@10` на `T0=-96ч` выше baseline `H-051` с нижней границей 95% CI
  парной разности > 0; `Recall@100` не ниже baseline;
- неотрицательный эффект на срезе `target_in_history=no` и холодных целях.

## Результаты

<!-- results:start -->
_Результаты появятся после запуска._
<!-- results:end -->

## Выводы и решение

Заполняется после прогона: что получилось, какой вывод, `decision`.
