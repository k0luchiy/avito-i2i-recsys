---
id: E-20261217-svd-derived-v4
hypothesis: H-023
status: done
owner: koluchiy
created: 2026-12-17
baseline: E-20261217-svd-ranker
decision: inconclusive
val_ndcg: 0.149985
recall_at_100: 0.379935
delta: -0.000299
delta_ci95: [-0.000885, 0.000291]
---

# E-20261217-svd-derived-v4

## Гипотеза

`H-023`: обогащение признаков SVD-рангами top-300 для всех кандидатов пула и
SVD-aware производными (`rr_max_all`, `rr_sum_all`, `n_sources_plus_svd300`,
`n_strong_plus_svd300`, `svd_only300`, `rank_best_all`, `svd_rank_gap_best`,
`q_svd300_candidates`) заставит ранкер `H-022` лучше использовать SVD-кандидатов
и поднимет `NDCG@10` выше `0.150284`.

## Что меняется

- пул/кэш не пересобирается: загружается
  `cache/ranker_graph_weighted_2win_T96_svd50.parquet` (5 051 799 строк, 50
  базовых признаков);
- добавляется `extra_rank_feature` по `artifacts/cluster_upload/svd_top300.npz`
  (`top_k=300`): `in_svd300`, `svd_rank300_capped`, `svd_rr300` для каждого
  кандидата пула, присутствующего в SVD top-300;
- `derived_features="v4"`: 47 признаков `v3` + 8 SVD-aware производных;
- модели, фолды, seed, подвыборка негативов и blend 1:1:1:1 — как в `H-022`;
- сравнение с `E-20261217-svd-ranker` парным бутстрепом.

## Критерий успеха (до запуска)

- 0 нарушений ограничений выдачи;
- OOF `NDCG@10` выше `0.150284`, нижняя граница 95% CI разности > 0;
- `Recall@100` фиксируется и сравнивается с `0.379976`.

## Результаты

<!-- results:start -->
_Обновлено автоматически: 2026-12-17T01:53:57; артефакты: `artifacts/runs/E-20261217-svd-derived-v4`_

Ранкер: `gbdt_ensemble`, 5-fold GroupKFold по `user_id`, признаков: 108, пул: `E-20261217-svd-ranker`.

| Метрика | Значение |
|---|---:|
| запросов в окне валидации | 789287 |
| запросов с непустым R_q | 35691 |
| строк в пуле кандидатов | 5051799 |
| **NDCG@10 OOF (mean_positive)** | **0.149985** |
| NDCG@10 (mean_all) | 0.006782 |
| **Recall@100 (mean_positive)** | **0.379935** |
| hit@10 | 0.2957 |
| нарушений ограничений | 0 |
| время выполнения, с | 1113.4 |

Сравнение OOF с `E-20261217-svd-ranker` (парный бутстреп, n=35691):

| Метрика | Δ (наша − baseline) | 95% CI | p(Δ≤0) |
|---|---:|---|---:|
| NDCG@10 | -0.000299 | [-0.000885, +0.000291] | 0.8260 |
| Recall@100 | -0.000041 | [-0.000411, +0.000332] | 0.5980 |

OOF NDCG@10 по отдельным моделям:

- `lgb_lambdarank`: 0.145090 (Recall@100 0.379734)
- `lgb_binary`: 0.147821 (Recall@100 0.380196)
- `cat_yetirank`: 0.149576 (Recall@100 0.379349)
- `cat_binary`: 0.148058 (Recall@100 0.379760)

Топ признаков по gain:

- `rr_max`: 136411.5
- `rr_sum`: 79006.2
- `hist_score_diff_qmean`: 54545.0
- `item_age_last_h`: 50933.3
- `hist_score_rank_pct_q`: 50931.3
- `rank_hist_capped`: 48281.5
- `item_msg_rate`: 40373.8
- `hist_score`: 39064.5
- `views_per_hour`: 36215.3
- `item_share_24h`: 32398.5
- `item_fav_rate`: 32069.3
- `item_age_first_h`: 31182.9
<!-- results:end -->

## Выводы и решение

OOF `NDCG@10 = 0.149985` против `0.150284` у `H-022` (Δ `-0.000299`,
95% CI `[-0.000885, +0.000291]`, `p(Δ≤0)=0.826`); `Recall@100 = 0.379935`
против `0.379976` (Δ в пределах шума); нарушений 0; время 1114 с; пул/кэш те же
5 051 799 строк, 108 признаков.

SVD-aware производные (`rr_max_all`, `rr_sum_all`, `n_sources_plus_svd300`,
`svd_only300`, `rank_best_all`, `svd_rank_gap_best`, `q_svd300_candidates`) не
попали в топ важности — как и в `H-022`, модель продолжает опираться на
history/expansion/i2i/popularity. **Решение: `inconclusive`** — критерий
`NDCG@10` не выполнен; подтверждено, что простого добавления SVD-рангов в
признаки недостаточно, чтобы конвертировать прирост `Recall@100` в top-10.
Следующие направления: более сильный retrieval (item2vec/two-tower/ALS на
полном лог-графе), либо калиброванный бленд SVD-скоров с ранкером и hard
negatives/top-10-ориентированное обучение.
