---
id: E-20261216-final-predictor
hypothesis: H-016
status: done
owner: koluchiy
created: 2026-12-16
baseline: E-20261216-union-priority
decision: accepted
val_ndcg: 0.144678
recall_at_100: 0.375825
delta: 0.003936
delta_ci95: [0.003391, 0.004478]
---

# E-20261216-final-predictor

## Гипотеза

`H-016`: финальная конфигурация `tools/predict.py` (4 источника без
`history_expansion`, event-weighted 2-window граф v2) сохраняет качество выше
baseline и точно измеряется на исторической отсечке.

## Что меняется

- источники и параметры 1-в-1 как в `tools/predict.py`: общий свежий cutoff
  `S = T0` (`snapshot_lag_hours=0`) и recent-популярность 24ч
  (`score_window_hours=24`);
  `user_history → anchor_i2i (v2, 2 окна по 7д, веса view=1/favorite=2/message=4,
  older_window_weight=0.5) → location_popularity → group_popularity`;
- без `history_expansion` (масштабируемость на 539 тыс. запросов);
- приоритетное слияние top-100 → top-10; split `T0 = -96ч`;
- сравнение с `E-20261216-union-priority` (`H-005`) парным бутстрепом.

## Критерий успеха (до запуска)

- 0 нарушений ограничений выдачи;
- `NDCG@10` и `Recall@100` выше baseline `H-001` (`0.011248` / `0.091538`);
- ожидается улучшение относительно `E-20261216-union-priority` за счёт
  event-weighted 2-window графа.

## Результаты

<!-- results:start -->
_Обновлено автоматически: 2026-12-19T01:02:43; артефакты: `artifacts/runs/E-20261216-final-predictor`_

Источник кандидатов: `union_priority`; cutoff `-96.0ч`.

| Метрика | Значение |
|---|---:|
| запросов в окне валидации | 789287 |
| запросов с непустым R_q | 35691 (0.0452) |
| пар запрос–цель | 81242 |
| **NDCG@10 (mean_positive)** | **0.144678** |
| NDCG@10 (mean_all) | 0.006542 |
| **Recall@100 кандидатогенерации (mean_positive)** | **0.375825** |
| Recall@100 (mean_all) | 0.016995 |
| hit@10 | 0.2855 |
| покрытие top-100 | 0.4933 |
| среднее число кандидатов на позитивный запрос | 100.0 |
| нарушений ограничений | 0 |
| время выполнения, с | 133.1 |

Сравнение с `E-20261216-union-priority` (парный бутстреп, n=35691):

| Метрика | Δ (наша − baseline) | 95% CI | p(Δ≤0) |
|---|---:|---|---:|
| NDCG@10 | +0.003936 | [+0.003391, +0.004478] | 0.0000 |
| Recall@100 | +0.043142 | [+0.040782, +0.045429] | 0.0000 |
<!-- results:end -->

## Выводы и решение

Обновлённая конфигурация `E-20261216-final-predictor` (соответствует текущему
`tools/predict.py`: `S = T0`, event-weighted 2-window i2i v2, recent-popularity
24ч, 4 источника без `history_expansion`) прошла валидацию на `T0 = -96ч`:
`NDCG@10 = 0.144678` и `Recall@100 = 0.375825` при 0 нарушениях ограничений.
Относительно `E-20261216-union-priority` (`H-005`, `0.140741` / `0.332683`)
получен значимый прирост: Δ NDCG `+0.003936` (95% CI
`[+0.003391, +0.004478]`, `p(Δ≤0)=0.0`), Δ Recall `+0.043142` (CI
`[+0.040782, +0.045429]`, `p=0.0`). Все критерии успеха выполнены.

**Решение: `accepted`** — эвристический `predict.py` остаётся валидным
масштабируемым fallback/инференсом для `requests_extra.parquet`; для
`answer.csv` используется более сильный ранкер `H-040` (см. `docs/production.md`).
