---
id: E-20261220-independent-extra-sources
hypothesis: H-051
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

# E-20261220-independent-extra-sources

## Гипотеза

`H-051`: передача `short24 RRF` и `archive_msg_seed_expansion` в ранкер как
двух независимых `extra_ranking`-источников с собственными `in/rank/rr/score/
support/max_cnt/co_weight` поднимет OOF `NDCG@10` относительно склеенного
`shortsrc` из `H-048` без потери `Recall@100`.

Контекст (диагностика `tools/diagnose_extra_sources.py`): в старом объединённом
пуле `short top-50 + archive top-100` 9 462 пары «запрос–цель» (11.6% всех целей,
84.9% archive-only пар) получают единый `shortsrc_rank > 50`; 2 089 из них
входят в archive top-10. Standalone `archive_msg` (`0.1018`/`0.3711`) сильнее
`short24` (`0.0964`/`0.2497`).

## Что меняется

- `candidates.extra_ranking` (один склеенный `shortsrc`) заменяется на
  `candidates.extra_rankings` из двух источников:
  - `shortsrc`: `short24_rrf_val_top100_v2.npz` (`top_k=50`);
  - `arch`: `archive_msg_val_top150_w5.npz` (`top_k=100`, с `/score/support/
    max_cnt/co_weight`, `anchor_seed_weight=5.0` по sweep `H-052`
    (см. `E-20261220-anchor-intent-retrieval`), intent-priority граф).
- `derived_features=v3` динамически учитывает оба префикса (`in_shortsrc/
  shortsrc_rr`, `in_arch/arch_rr`) в `n_sources`, `rr_max`, `rr_sum`.
- Пул/признаки/модели/гиперпараметры/веса/фолды — как в `H-048`, меняются
  только признаки двух extra-источников; train-кэши `-168/-144/-120ч` нужно
  пересобрать с тем же новым набором признаков.
- Код поддержки: `tools/evaluate_ranker.py` (`_extra_ranking_cfgs`,
  `_load_extra_ranking` с optional-массивами), `tools/build_short_source_ranking.py`
  и `tools/build_archive_msg_ranking.py` (сохраняют `scores/support/max_cnt/
  co_weight`), `tools/build_multicutoff_caches.py --separate-extra-sources`.

```bash
# 1) v2-ранжирования для валидационной отсечки (уже содержат scores/support/...)
uv run python tools/build_short_source_ranking.py \
  --requests artifacts/cluster_upload/val_requests.parquet --cutoff-hours -96 \
  --out artifacts/cluster_upload/short24_rrf_val_top100_v2.npz
uv run python tools/build_archive_msg_ranking.py \
  --config configs/E-20261220-anchor-intent-retrieval/config.py \
  --requests artifacts/cluster_upload/val_requests.parquet --cutoff-hours -96 \
  --top-k 150 --out artifacts/cluster_upload/archive_msg_val_top150_w5.npz
# 2) кэш валидации, полный derived-кэш и multi-cutoff кэши (-168/-144/-120)
#    с раздельными источниками
uv run python tools/evaluate_ranker.py configs/E-20261220-independent-extra-sources/config.py --cache-only
uv run python tools/export_full_cache.py \
  --config configs/E-20261220-independent-extra-sources/config.py \
  --out artifacts/cluster_upload/h051_val_full171.parquet
PYTHONPATH=src uv run python tools/build_multicutoff_caches.py \
  --config configs/E-20261220-independent-extra-sources/config.py \
  --cutoffs -168 -144 -120 --separate-extra-sources \
  --archive-top-k 150 --anchor-seed-weight 5.0 \
  --cache-prefix h051_sep --out-prefix h051_train \
  --reference-meta artifacts/cluster_upload/h051_val_full171.parquet.meta.json
```

## Критерий успеха (до запуска)

- 0 нарушений ограничений выдачи;
- OOF `NDCG@10` на `T0=-96ч` выше `0.176040` (`H-048`), нижняя граница 95% CI
  парной разности > 0;
- `Recall@100` не ниже `0.444711` (пул/источники те же, меняется только
  представление признаков; допускается ±0 в пределах шума).
- Дополнительно фиксируются срезы `target_in_history=yes/no` и `archive-only`.

## Результаты

<!-- results:start -->
_Результаты появятся после запуска._
<!-- results:end -->

## Выводы и решение

Заполняется после прогона: что получилось, какой вывод, `decision`.
