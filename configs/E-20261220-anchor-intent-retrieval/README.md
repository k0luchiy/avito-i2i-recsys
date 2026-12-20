---
id: E-20261220-anchor-intent-retrieval
hypothesis: H-052
status: running          # planned | running | done | abandoned
owner: "koluchiy"
created: 2026-12-20
baseline: E-20261219-archive-msg-retrieval
decision: null          # accepted | rejected | inconclusive | null
val_ndcg: null          # NDCG@10 (заполняется инструментом/вручную после прогона)
recall_at_100: null     # Recall@100 кандидатогенерации, если применимо
delta: null
delta_ci95: null
---

# E-20261220-anchor-intent-retrieval

## Гипотеза

`H-052`: сохранение `favorite`/`first_text_message`-объявлений при отборе
сессии пользователя в i2i/raw-графах (приоритет intent над `view` внутри
`max_items_per_user_group`) и вес `anchor_seed_weight=3.0` (вместо жёсткого
`1.0`) в `archive_msg_seed_expansion` поднимут качество графового retrieval
на `T0=-96ч` относительно `H-044` (`NDCG@10=0.1019`, `Recall@100=0.3711`).

## Что меняется

- `src/avito_i2i/snapshots/i2i.py` (`build_i2i_graph`,
  `_window_pair_stats`/`build_i2i_graph_weighted`) и
  `src/avito_i2i/snapshots/raw_graph.py`: при отборе
  `max_items_per_user_group` сортировка сначала по наличию
  `favorite`/`first_text_message`, затем по свежести `view` — intent-события
  больше не вытесняются длинной сессией просмотров.
- `tools/probe_new_retrieval.py` / `tools/build_archive_msg_ranking.py`:
  параметризован `anchor_seed_weight` (default `1.0` для обратной
  совместимости; по sweep `H-052` в конфиге выбран `5.0`), добавлен CLI-флаг
  `--anchor-seed-weight`.
- `build_archive_msg_ranking.py` дополнительно сохраняет в npz `scores`,
  `support`, `max_cnt`, `co_weight` (для раздельных признаков `H-051`).
- Конфиг наследует `probe` из `E-20261219-archive-msg-retrieval`; по итогам
  sweep `anchor_seed_weight` выбран `5.0` (баланс NDCG/Recall/покрытия).

## Критерий успеха (до запуска)

- 0 нарушений ограничений выдачи;
- standalone probe-метрики `archive_msg_seed_expansion` на `T0=-96ч`:
  `Recall@100 > 0.3711` и/или `NDCG@10 > 0.1019` (baseline `H-044`), без
  падения числа новых пар «запрос–цель» вне пула `H-040`;
- затем ранкер на обновлённом пуле должен дать OOF `NDCG@10` выше `0.176040`
  (`H-048`) с нижней границей 95% CI парной разности > 0.

## Результаты

<!-- results:start -->
### Этап 1. Standalone probe (`tools/probe_new_retrieval.py`, `T0=-96ч`, `S=T0`)

`archive_msg_seed_expansion` (undirected, top-100, `anchor_seed_weight=3.0`,
intent-priority отбор сессий, 7д×2 граф):

| Метрика | `H-044` baseline (`anchor_seed_weight=1.0`, старый отбор) | `H-052` v2 | Δ |
|---|---:|---:|---:|
| source NDCG@10 | 0.101892 | **0.133320** | **+0.031428** |
| source Recall@100 | 0.371124 | **0.396517** | **+0.025393** |
| hit@10 | 0.2346 | **0.2894** | **+0.0548** |
| покрыто запросов | 17 356 (48.6%) | **18 104 (50.7%)** | +748 |
| новых пар вне пула `H-040` | 3 872 | **4 447** | +575 |
| рёбер графа | 7 594 540 | 7 618 543 | +24 003 |

Также обновлён `short24 RRF` (top-50, intent-priority): standalone
`NDCG@10 0.0964 → 0.1081`, `Recall@100 0.2497 → 0.2713`; union-пул двух
источников покрывает 35.6% пар «запрос–цель» против 33.7% в baseline-файлах
(`analysis/extra_sources_v2.md`). Артефакты:
`artifacts/runs/E-20261220-anchor-intent-retrieval/probe_undirected.json`,
`artifacts/cluster_upload/archive_msg_val_top150_v2.npz` (с `scores/support/
max_cnt/co_weight`), `short24_rrf_val_top100_v2.npz`.

### Этап 1b. Sweep `anchor_seed_weight` (`1.0 / 3.0 / 5.0 / 8.0`, intent-priority включён)

| Вес anchor | NDCG@10 | Recall@100 | hit@10 | покрыто запросов | новых пар вне `H-040` |
|---:|---:|---:|---:|---:|---:|
| 1.0 (только intent-priority) | 0.129491 | 0.393822 | 0.2842 | 18 001 (50.44%) | 4 354 |
| 3.0 (текущий v2-артефакт) | 0.133320 | 0.396517 | 0.2894 | 18 104 (50.72%) | 4 447 |
| **5.0 (лучший баланс)** | **0.135214** | **0.397106** | **0.2923** | **18 120 (50.77%)** | **4 485** |
| 8.0 | **0.136479** | 0.396804 | **0.2929** | 18 106 (50.73%) | **4 515** |

Разложение эффекта: intent-priority при `anchor=1.0` уже даёт
`0.1019 → 0.1295` NDCG и `0.3711 → 0.3938` Recall относительно `H-044`;
повышение веса anchor `1.0 → 3.0` добавляет `+0.0038` NDCG / `+0.0027`
Recall; `3.0 → 5.0` — ещё `+0.0019` / `+0.0006`, `5.0 → 8.0` — `+0.0013`
NDCG при `-0.0003` Recall и `-14` покрытых запросов. По балансу
NDCG/Recall/покрытия оптимум около **5.0**; для этапа 2 нужно выбрать
`5.0` (потребуется пересобрать `archive_msg_val_top150_v2.npz` с этим весом)
либо оставить уже собранный `3.0`. Артефакты sweep:
`artifacts/runs/E-20261220-anchor-seed-w{1.0,5.0,8.0}/probe_undirected.json`
и исходный `E-20261220-anchor-intent-retrieval/probe_undirected.json` (3.0).

### Этап 2. Ранкер на обновлённом пуле

Ожидает запуска на кластере (нужна пересборка кэшей с `archive w5` +
`shortsrc v2` и обучение 3 моделей на `T0=-96ч`; см. `H-051`/
`E-20261220-independent-extra-sources`). Локально обучение не запускается —
по регламенту проекта это кластерная задача; подготовительные шаги и
Slurm-скрипты: `tools/slurm_h051_prepare.sh`, `tools/slurm_h051_oof.sh`.
<!-- results:end -->

## Выводы и решение

Этап 1 (retrieval probe) подтверждён с большим запасом: intent-priority
сохранение `favorite`/`first_text_message` в сессиях и вес якоря `3.0`
поднимают standalone `NDCG@10` `archive_msg` на `+0.0314` и `Recall@100` на
`+0.0254`, увеличивая число новых пар вне пула `H-040` до 4 447. Sweep
показал, что вес `5.0` даёт лучший баланс (`0.1352`/`0.3971`, 4 485 новых
пар), `8.0` — чуть выше NDCG (`0.1365`) при небольшом снижении Recall;
целесообразно пересобрать v2-артефакт с весом `5.0`. Этап 2
(интеграция в ранкер) запускается на кластере и ещё не выполнялся, поэтому
финальный `decision` пока не выставлен (`status: running`).
