---
id: E-20261218-recent-conversion-activity
hypothesis: H-037
status: done
owner: koluchiy
created: 2026-12-18
baseline: E-20261218-short-graph-features
decision: inconclusive
val_ndcg: 0.16671
recall_at_100: 0.40222
delta: -0.000368
delta_ci95: [-0.001009, 0.000259]
---

# E-20261218-recent-conversion-activity

## Гипотеза

`H-037`: `H-034` показал, что свежие item activity stats (`item_age_last_h`,
`item_share_24h`, `item_views_24h`, `views_per_hour`) входят в топ важности и
свежий cutoff дал `+0.0144` NDCG@10; `H-036` подтвердил, что свежие 24ч-графовые
признаки дают ещё `+0.0012`. Сейчас recent-окно 24ч отслеживает только `view`, а
`favs_all`/`msgs_all` — только all-time. При цели `first_text_message` недавние
избранные и сообщения по объявлению и их конверсия на просмотр за `(S-24ч, S]` —
прямой свежий сигнал интереса.

## Что меняется

- `T0 = -96ч`, `S = T0` (`snapshot_lag_hours=0`); пул, источники, фолды, short-graph признаки и
  модели — как в `H-036` (top-100, 3 569 019 строк, seed 42, `max_neg=50`);
- `build_item_activity_stats` дополнительно возвращает `favs_24h`, `msgs_24h`
  за `(S-24ч, S]`;
- к 103 признакам `H-036` (94 базовых + 9 short-graph) добавляются 8
  recent-conversion признаков (итого 111):
  - `item_favs_24h`, `item_msgs_24h`,
    `item_fav_rate_24h = favs_24h/(views_24h+1)`,
    `item_msg_rate_24h = msgs_24h/(views_24h+1)`;
  - `anchor_favs_24h`, `anchor_msgs_24h`, `anchor_fav_rate_24h`,
    `anchor_msg_rate_24h`;
- модели `H-031`: `lgb_lambdarank` (0.5), `lgb_binary` (0.25),
  `cat_yetirank` (1.0); `save_oof=true`;
- кэш `cache/ranker_graph_weighted_2win_T96_fresh0_short24_actconv.parquet`;
- сравнение с `E-20261218-short-graph-features` (`0.167078`) парным бутстрепом.

## Критерий успеха (до запуска)

- 0 нарушений ограничений выдачи;
- OOF `NDCG@10` ансамбля выше `0.167078`, нижняя граница 95% CI разности > 0;
- `Recall@100` фиксируется (`0.402220`, пул не меняется).

## Результаты

<!-- results:start -->
_Обновлено автоматически: 2026-12-18T12:14:48; артефакты: `artifacts/runs/E-20261218-recent-conversion-activity`_

Ранкер: `gbdt_ensemble`, 5-fold GroupKFold по `user_id`, признаков: 111, пул: `E-20261218-short-graph-features`.

| Метрика | Значение |
|---|---:|
| запросов в окне валидации | 789287 |
| запросов с непустым R_q | 35691 |
| строк в пуле кандидатов | 3569019 |
| **NDCG@10 OOF (mean_positive)** | **0.166710** |
| NDCG@10 (mean_all) | 0.007539 |
| **Recall@100 (mean_positive)** | **0.402220** |
| hit@10 | 0.3224 |
| нарушений ограничений | 0 |
| время выполнения, с | 1343.3 |

Сравнение OOF с `E-20261218-short-graph-features` (парный бутстреп, n=35691):

| Метрика | Δ (наша − baseline) | 95% CI | p(Δ≤0) |
|---|---:|---|---:|
| NDCG@10 | -0.000368 | [-0.001009, +0.000259] | 0.8765 |
| Recall@100 | +0.000000 | [+0.000000, +0.000000] | 1.0000 |

OOF NDCG@10 по отдельным моделям:

- `lgb_lambdarank`: 0.163495 (Recall@100 0.402220)
- `lgb_binary`: 0.161149 (Recall@100 0.402220)
- `cat_yetirank`: 0.165851 (Recall@100 0.402220)

Топ признаков по gain:

- `rr_max`: 174081.1
- `item_age_last_h`: 58168.8
- `rr_sum`: 47399.9
- `hist_score_diff_qmean`: 47034.2
- `hist_span_h`: 45886.1
- `item_msg_rate`: 38511.6
- `item_age_first_h`: 37704.3
- `views_per_hour`: 36933.5
- `views24_ratio_smooth`: 32743.7
- `item_fav_rate`: 30988.1
- `hist_score_rank_pct_q`: 27399.7
- `hist_pool_size`: 25632.1
<!-- results:end -->

## Выводы и решение

Recent-conversion признаки активности за 24ч (`item/anchor_favs_24h`,
`item/anchor_msgs_24h`, их rates) не дали прироста поверх `H-036`:
`NDCG@10 = 0.166710` против `0.167078` (Δ `-0.000368`, 95% CI
`[-0.001009, +0.000259]`, `p(Δ≤0)=0.8765`), `hit@10 = 0.3224` против `0.3240`;
`Recall@100` не изменился (`0.402220`, тот же пул). По моделям эффект
разнонаправленный: `cat_yetirank` чуть вырос (`0.165851` против `0.165592` у
`H-036`), `lgb_lambdarank` вырос заметнее (`0.163495` против `0.161486`), но
`lgb_binary` просел (`0.161149` против `0.162473`), и в фиксированном бленде
`[0.5, 0.25, 1.0]` это не компенсировалось.

**Решение: `inconclusive`** — критерий по NDCG@10 не выполнен; `H-036`
(`0.167078`) остаётся лучшей офлайн-конфигурацией. Свежие conversion-признаки
можно попробовать с переподобранными весами/CatBoost-only, но в текущем виде
они не улучшают бленд.
