# avito-i2i-recsys — i2i рекомендательная система AvitoBootcamp

Решение тестового задания AvitoBootcamp: item-to-item рекомендательная
система по логу событий (103 млн событий) и метаданным объявлений (18,7 млн
объявлений). Для каждого запроса выдаётся до 10 активных объявлений той же
`microcat_id` и `region_id`, что и опорное объявление (`anchor`), с учётом
избранного/просмотров пользователя и без уже написанных продавцу объявлений.

## Что сдаётся

| Файл | Назначение | Проверка |
|---|---|---|
| [`answer.csv`](answer.csv) | ответ для `requests.parquet` (31 038 запросов), Stepik | `31 038` строк, `4.00 МБ`, 0 нарушений ограничений |
| [`answer_extra.csv`](answer_extra.csv) | ответ для `requests_extra.parquet` (539 098 запросов), GitHub | `539 098` строк, `69.65 МБ`, 0 нарушений ограничений |
| [`docs/production.md`](docs/production.md) | описание продового использования | обязательная часть задания |
| [`HYPOTHESES.md`](HYPOTHESES.md) | журнал гипотез и результатов | 57 гипотез, парный бутстреп, CI |

Финальный `answer.csv` собран ансамблем `H-050`: CatBoost/LightGBM на 161
признаке, обучение на 7 исторических отсечках
`-168/-144/-120/-96/-72/-48/-24ч` (вся доступная история до `0`), свежий общий
снапшот `S=0`, `top-150` кандидатов (`short24 RRF` + архивно-messaged
retrieval). Валидация — [`tools/validate_answer.py`](tools/validate_answer.py).

`answer_extra.csv` сгенерирован масштабируемым чанковым инференсом
[`tools/predict.py`](tools/predict.py) (`S=0`, recent-popularity 24ч,
user-history + anchor-i2i + popularity).

## Ключевые результаты на исторической валидации

Основная метрика — `NDCG@10` на запросах с непустым `R_q`; дополнительно —
`Recall@100` кандидатогенерации. Для сравнения используется парный бутстреп по
запросам (2000 выборок, 95% CI).

| Этап | Конфигурация | NDCG@10 | Recall@100 |
|---|---|---:|---:|
| Baseline | популярность `view` в `(microcat, region)` | 0.011248 | 0.091538 |
| История + i2i + ранкер | `H-017` ансамбль GBDT | 0.148964 | 0.374272 |
| Свежий снапшот `S=T0` | `H-034` | 0.165893 | 0.402220 |
| Short24 + activity + liveness | `H-040` / `H-043` | 0.170879 → 0.172564 | 0.423265 → 0.424154 |
| Архивный retrieval (`first_text_message` seed) | `H-044` | 0.172032 | 0.436352 |
| Multi-cutoff обучение | `H-046` | 0.175658 | 0.436122 |
| Расширение пула до top-150 | `H-047` | 0.172449 | 0.443980 |
| **Лучшая конфигурация на `T0=-96ч`** | **`H-048`** | **0.176040** | **0.444711** |
| **Recency-retrain для теста (`T0=-24ч` holdout)** | **`H-050`** | **0.155931** | 0.384856 |
| `H-050` baseline на том же holdout (`H-048`) | — | 0.154254 | 0.384421 |

`H-050` улучшил свежий holdout `T0=-24ч` на `+0.00168` NDCG (95% CI
`[+0.00120, +0.00218]`, `p<0.001`) относительно `H-048`; именно его модели
использованы для итогового `answer.csv`.

### Диагностика 2026-12-20

- **Survivorship bias** ([`analysis/survivorship_bias.md`](analysis/survivorship_bias.md)):
  доля пар «запрос–цель», отсутствующих в `catalog.parquet` на `t=0`, растёт с
  удалением отсечки: `-168ч: 34.48%`, `-144ч: 29.70%`, `-120ч: 26.70%`,
  `-96ч: 24.12%`, `-72ч: 20.98%`, `-48ч: 12.95%`, `-24ч: 3.16%`.
- **Само-утечка при `S=T0`** ([`analysis/self_leak_s_t0.md`](analysis/self_leak_s_t0.md)):
  на `T0=-96ч` у 81.07% позитивных запросов есть собственные события
  пользователя в `(t_req, T0]`; 8.56% пар «запрос–цель» имеют событие самого
  пользователя по цели, 4.52% образуют self-edge в `short24`-графе (3.95% — с
  событием после anchor).
- **Раздельные extra-источники и intent-priority** (`H-052`,
  [`analysis/extra_sources_v2.md`](analysis/extra_sources_v2.md)):
  `archive_msg` standalone `NDCG@10 0.1019 → 0.1333`, `Recall@100 0.3711 →
  0.3965` (вес anchor `3.0`); при `anchor_seed_weight=5.0` —
  `0.1352/0.3971`, 4 485 новых пар вне пула `H-040`.
- **Проверка кандидата `H-051`** (`E-20261220-final-h051`): на `T0=-96ч`
  двухмодельный бленд `0.177673/0.452027`, но на свежем `T0=-24ч` —
  `0.153095/0.387343` против `H-050` `0.155931/0.384856` (`ΔNDCG -0.0028`),
  поэтому в итоговый `answer.csv` не пошёл; кандидат сохранён в
  `artifacts/answer_h051.csv`.
- **Методы бленда** (`H-055`): `rank_pct` и `softmax_avg` значимо хуже
  `zscore_avg`; вопрос закрыт.

Полный журнал — [`HYPOTHESES.md`](HYPOTHESES.md), детали — в
[`configs/`](configs/) и [`docs/`](docs/).

## Архитектура решения

1. **Кандидатогенерация (top-150):**
   - `user_history` — просмотры/избранное пользователя в той же группе до
     `anchor_view_offset_us`;
   - `history_expansion` — соседи истории пользователя по event-weighted
     co-visitation графу (7д×2 окна, intent-priority отбор сессий);
   - `anchor_i2i` — соседи опорного объявления по графу;
   - `location_popularity` / `group_popularity` — recent-popularity 24ч;
   - `short24 RRF` — свежий короткий граф 24ч (short expansion + short i2i);
   - `archive_msg_seed_expansion` — граф по всему логу, включая архивные
     объявления вне каталога и `first_text_message` как seed
     (архивные мосты; top-100);
   - фильтры: каталог, та же `microcat_id`/`region_id`, `item != anchor`,
     исключение уже написанных пользователю объявлений.
2. **Признаки (161 для финального ранкера):** User×Candidate (история,
   повторные просмотры, свежесть), Anchor×Candidate (i2i, expansion,
   локация), item/anchor statistics по окнам 6ч/12ч/24ч/72ч/168ч/всё время,
   liveness (уникальные пользователи, возвраты, ускорения), short-activity,
   derived within-query признаки, ранги источников и согласие источников.
3. **Ранжирование:** ансамбль `LightGBM lambdarank` + `LightGBM binary` +
   `CatBoost YetiRank`, z-score бленд внутри запроса (веса `0.5/0.25/1.0` по
   умолчанию, nested-подбор весов проверен в `H-031`).
4. **Валидация без утечек:** исторические отсечки `T0` с окнами запросов
   `(T0-6ч, T0]` и целей `(T0, T0+24ч]`; пользовательские признаки строго до
   `anchor_view_offset_us`; глобальные снапшоты — на зафиксированном cutoff;
   парный бутстреп; мульти-cutoff обучение и holdout `T0=-24ч`.

Подробнее: [`docs/architecture.md`](docs/architecture.md),
[`docs/validation.md`](docs/validation.md), [`docs/diagnostics.md`](docs/diagnostics.md).

## Структура репозитория

```text
├── answer.csv / answer_extra.csv   итоговые ответы
├── docs/                  постановка, архитектура, валидация, прод, диагностика
├── configs/               воспроизводимые эксперименты E-* (config.py + README.md)
├── src/avito_i2i/         core, data, snapshots, candidates, features, ranking,
│                          validation, inference, tracking
├── tools/                 CLI-утилиты: оценка, обучение, инференс, диагностика,
│                          экспорт кэшей, Slurm-скрипты
├── tests/                 unit-тесты метрик, фильтров, графов, признаков, кэша
├── analysis/              компактные отчёты диагностики (survivorship, self-leak,
│                          extra sources)
├── data/                  сырые parquet (gitignored, кроме README)
└── artifacts/             модели, кэши, запуски (gitignored)
```

## Быстрый старт

```bash
uv sync --extra dev
uv run pytest
uv run python tools/validate_answer.py answer.csv --requests requests.parquet --max-size-mb 5
uv run python tools/validate_answer.py answer_extra.csv --requests requests_extra.parquet
```

Сырые данные положить в `data/` (`catalog.parquet`, `history.parquet`,
`requests.parquet`, `requests_extra.parquet`); путь переопределяется
`AVITO_DATA_DIR`, артефакты — `AVITO_WORK_DIR`.

### Воспроизведение финального `answer.csv` (`H-050`)

```bash
# 1) short24 RRF-кандидаты для тестовых запросов (S=0)
uv run python tools/build_short_source_ranking.py --requests requests.parquet --cutoff-hours 0 \
  --exp-weight 1.0 --i2i-weight 0.5 \
  --out artifacts/cluster_upload/short24_rrf_requests_top100.npz

# 2) архивно-messaged retrieval-кандидаты (S=0)
PYTHONPATH=src uv run python tools/build_archive_msg_ranking.py \
  --config configs/E-20261219-multicutoff-top150/config.py \
  --requests requests.parquet --cutoff-hours 0 \
  --out artifacts/cluster_upload/archive_msg_requests_top100.npz

# 3) объединить top-50 short24 + top-100 archive_msg (top-150)
uv run python tools/combine_extra_rankings.py \
  --primary artifacts/cluster_upload/short24_rrf_requests_top100.npz \
  --secondary artifacts/cluster_upload/archive_msg_requests_top100.npz \
  --top-primary 50 --top-secondary 100 \
  --out artifacts/cluster_upload/archive100_short50_rrf_requests_top150.npz

# 4) обучение финальных моделей H-050 на 7 отсечках
PYTHONPATH=src uv run python tools/train_final_ranker.py \
  configs/E-20261219-recency-retrain/config.py --models-dir artifacts/models/h050_final \
  --multicutoff --base-cache artifacts/cluster_upload/h047_full161.parquet \
  --extra-cache=-72=artifacts/cluster_upload/h050_t72_full161.parquet \
  --extra-cache=-48=artifacts/cluster_upload/h050_t48_full161.parquet \
  --extra-cache=-24=artifacts/cluster_upload/h050_t24_full161.parquet --no-derived

# 5) инференс и проверка
PYTHONPATH=src uv run python tools/evaluate_ranker.py \
  configs/E-20261219-recency-retrain/config.py \
  --infer-requests requests.parquet --test-cache cache/requests_h048_infer.parquet \
  --models-dir artifacts/models/h050_final --output answer.csv --top-out 10 \
  --set candidates.extra_ranking.path=artifacts/cluster_upload/archive100_short50_rrf_requests_top150.npz
uv run python tools/validate_answer.py answer.csv --requests requests.parquet --max-size-mb 5
```

`answer_extra.csv` воспроизводится эвристическим `tools/predict.py --output ""`
(~211 с на 539 тыс. запросов).

## Диагностика и дополнительные инструменты

```bash
uv run python tools/diagnose_survivorship.py      # survivorship bias по отсечкам
uv run python tools/diagnose_self_leak.py         # само-утечка при S=T0
uv run python tools/diagnose_extra_sources.py     # потеря ранга archive_msg при склейке
uv run python tools/hypotheses.py --check         # актуальность таблицы гипотез
```

Новые эксперименты 2026-12-20 (`H-051`–`H-057`) и Slurm-скрипты для кластера:
раздельные `extra_rankings`, `anchor_seed_weight`, `derived_features=v5`,
`event_type_features`, `group_affinity`, unfreeze GBDT — см. `configs/E-20261220-*`
и `tools/slurm_h05*.sh`. Подробности продового использования —
[`docs/production.md`](docs/production.md).
