# AvitoBootcamp — i2i-рекомендательная система

Учебно-соревновательный проект по тестовому заданию AvitoBootcamp: построить
item-to-item рекомендательную систему по логу событий и метаданным объявлений,
сгенерировать top-10 для тестовых запросов и описать продовое использование.

> **Статус:** реализованы воспроизводимый пайплайн, историческая валидация
> (`T0 = -96ч`), кандидатогенерация, признаки и GBDT-ранжирование; лучшая
> офлайн-конфигурация — `H-048`: многодневное обучение на 4 отсечках
> (`-168/-144/-120/-96ч`) на расширенном пуле `top-150` (top-50 short24 RRF +
> top-100 архивно-messaged retrieval, liveness- и short-activity-признаки,
> 161 признак; ансамбль `H-031` веса `0.5/0.25/1.0`) —
> **`NDCG@10 = 0.176040`, `Recall@100 = 0.444711`**; `H-046` (многодневное
> обучение) — `0.175658`/`0.436122`; `H-047` (пул top-150) —
> `0.172449`/`0.443980`; `H-045` — `0.172639`/`0.436874`; `H-043` —
> `0.172564`/`0.424154`; `H-044` — `0.172032`/`0.436352`; `H-040` —
> `0.170879`/`0.423265`; `H-038` — `0.168094`/`0.422722`; `H-036` —
> `0.167078`; `H-034` — `0.165893`; `H-031` — `0.151521`. `H-049` (top-200) —
> `0.175993`/`0.448368` (Recall значимо выше, NDCG в пределах шума).
> `H-050` (recency) — переобучение с отсечками до `-24ч`: holdout `T0=-24ч`
> `0.155931` против `0.154254` у `H-048` (Δ `+0.00168`, CI > 0),
> платформенный `answer.csv` пересобран на `H-050`.
> `answer.csv` и `answer_extra.csv` проходят `tools/validate_answer.py`.

## Документация

| Документ | О чём |
|---|---|
| [`docs/TASK.md`](docs/TASK.md) | постановка задачи, описание данных, метрики, формат ответа, открытые вопросы |
| [`docs/architecture.md`](docs/architecture.md) | предлагаемое устройство кода и поток данных |
| [`docs/validation.md`](docs/validation.md) | протокол исторических отсечек, метрики и анти-утечки |
| [`docs/production.md`](docs/production.md) | черновик описания продового использования (обязательная часть сдачи) |
| [`AGENTS.md`](AGENTS.md) | правила работы, контракт экспериментов и анти-утечек |
| [`CONTRIBUTING.md`](CONTRIBUTING.md) | краткая инструкция для человека |
| [`HYPOTHESES.md`](HYPOTHESES.md) | журнал гипотез и результатов экспериментов |

## Данные

Сырые данные лежат в `data/` и не коммитятся в git:

- `data/catalog.parquet` — каталог объявлений (18,7 млн строк);
- `data/history.parquet` — история действий (103,2 млн событий);
- `data/requests.parquet` — 31 038 запросов для Stepik;
- `data/requests_extra.parquet` — 539 098 запросов для GitHub-решения;
- `data/README.md` — исходное описание данных из архива.

Путь к данным можно переопределить переменной `AVITO_DATA_DIR`, путь к артефактам —
`AVITO_WORK_DIR` (по умолчанию `artifacts/`).

## Структура репозитория

```text
├── docs/                    документация (задача, архитектура, валидация, прод)
├── configs/
│   ├── _base_/              базовые конфиги (data, validation, ...)
│   ├── _template_/          шаблон эксперимента
│   └── E-YYYYMMDD-slug/     эксперименты (README.md + config.py)
├── src/avito_i2i/
│   ├── core/                конфиги с наследованием, пути, реестры
│   ├── data/                чтение и схемы данных
│   ├── snapshots/           снапшоты статистик и i2i-графов
│   ├── candidates/          источники кандидатов и фильтры
│   ├── features/            признаки кандидатов и запросов
│   ├── ranking/             эвристики и обученные ранкеры
│   ├── validation/          исторические запросы/цели, метрики, бутстреп
│   ├── inference/           батчевый скоринг, запись и проверка ответов
│   └── tracking/            обновление README экспериментов и HYPOTHESES.md
├── tools/                   CLI-утилиты
├── tests/                   unit-тесты инфраструктуры и контрактов
├── analysis/                воспроизводимый EDA и анализ ошибок
├── data/                    сырые данные (gitignored)
└── artifacts/               снапшоты, модели, запуски (gitignored)
```

## Быстрый старт

```bash
uv sync --extra dev
uv run pytest
```

Создать новый эксперимент:

```bash
uv run python tools/new_experiment.py my-idea --hypothesis H-001 --owner <ник> --base validation
```

Пересобрать таблицу в `HYPOTHESES.md` по README экспериментов:

```bash
uv run python tools/hypotheses.py
```

Проверить готовый файл ответа:

```bash
uv run python tools/validate_answer.py answer.csv --requests requests.parquet
```

## Текущие результаты на валидации `T0 = -96ч`

| Эксперимент | Гипотеза | NDCG@10 (mean_positive) | Recall@100 (mean_positive) | Решение |
|---|---|---:|---:|---|
| `E-20261216-baseline-popularity` | H-001 | 0.011248 | 0.091538 | accepted (baseline) |
| `E-20261216-loc-popularity` | H-002 | 0.011734 | 0.091042 | inconclusive |
| `E-20261216-anchor-i2i` | H-004 | 0.034219 | 0.117350 | accepted |
| `E-20261216-user-history` | H-003 | 0.133890 | 0.249730 | accepted |
| `E-20261216-union-priority` | H-005 | 0.140741 | 0.332683 | accepted |
| `E-20261216-history-expansion` | H-006 | 0.140891 | **0.367379** | inconclusive (Recall↑) |
| `E-20261216-union-rrf` | H-007 | 0.096476 | 0.367379 | rejected |
| `E-20261216-gbdt-ranker` | H-008 | 0.141628 | 0.367379 | inconclusive |
| `E-20261216-ranker-v2` | H-009 | 0.142710 | 0.367379 | accepted |
| `E-20261216-graph-weighted` | H-010 | 0.143877 | 0.369088 | accepted |
| `E-20261216-ranker-ensemble` | H-011 | 0.146448 | 0.369088 | accepted |
| `E-20261216-graph-2window` | H-012 | **0.146863** | **0.374272** | inconclusive (Recall↑) |
| `E-20261216-ranker-ensemble3` | H-013 | **0.147033** | 0.374272 | inconclusive |
| `E-20261216-snapshot-freshness` | H-014 | 0.153290 (priority) | **0.408548** | accepted |
| `E-20261216-balanced-pool` | H-015 | 0.104368 (RRF) | 0.376852 | accepted (Recall↑) |
| `E-20261216-catboost-ensemble` | H-017 | 0.148964 | 0.374272 | accepted |
| `E-20261216-derived-features` | H-018 | 0.149783 | 0.374272 | accepted |
| `E-20261216-combined-v3-catboost` | H-019 | **0.150382** | 0.374272 | inconclusive (best point) |
| `E-20261216-svd-retrieval` | H-020 | — | 0.124692 (SVD) | accepted (coverage 0.4922→0.5180) |
| `E-20261217-svd-raw-dot` | H-021 | — | 0.109412 (SVD) | rejected (raw dot хуже) |
| `E-20261217-svd-ranker` | H-022 | 0.150284 | 0.379976 | inconclusive (Recall↑) |
| `E-20261217-svd-derived-v4` | H-023 | 0.149985 | 0.379935 | inconclusive |
| `E-20261217-time-graph` | H-024 | 0.149828 | 0.374272 | rejected |
| `E-20261217-source-experts` | H-025 | 0.148521 | 0.374272 | rejected (diversity↑, stack < baseline) |
| `E-20261217-neural-listwise` | H-026 | 0.133547 (standalone) / 0.145114 (blend) | 0.374272 | rejected (blend < baseline) |
| `E-20261217-full-negatives` | H-027 | 0.149336 | 0.374272 | rejected (full negatives hurt) |
| `E-20261217-stack-strong-meta` | H-028 | 0.150115 | 0.374272 | inconclusive (meta stack ≤ equal blend) |
| `E-20261217-recent-pop-pool` | H-029 | **0.150724** | **0.381392** | inconclusive (best NDCG point; Recall↑) |
| `E-20261217-wide-pool140` | H-030 | 0.150217 | **0.388818** | inconclusive (Recall↑; CatBoost↑, LGB↓) |
| `E-20261217-blend-nested` | H-031 | **0.151521** | 0.374272 | **accepted** (nested weights `[0.5,0.25,1,0]`) |
| `E-20261217-qrel-features` | H-032 | 0.149922 | 0.374272 | rejected (qrel features hurt) |
| `E-20261217-cat-bagging` | H-033 | 0.151331 | 0.374272 | inconclusive (bagging ≤ H-031) |
| `E-20261217-fresh-snapshot` | H-034 | **0.165893** | 0.402220 | **accepted** (свежий cutoff `S=T0`, Δ +0.0144) |
| `E-20261218-convpop-source` | H-035 | 0.165766 | **0.409594** | inconclusive (Recall↑, NDCG flat) |
| `E-20261218-short-graph-features` | H-036 | **0.167078** | 0.402220 | **accepted** (24ч short graph features, Δ +0.0012) |
| `E-20261218-recent-conversion-activity` | H-037 | 0.166710 | 0.402220 | inconclusive (recent conversion features ≤ H-036) |
| `E-20261218-short-source` | H-038 | **0.168094** | **0.422722** | **accepted** (short24 RRF top-50, Δ +0.0010 NDCG, +0.0205 Recall) |
| `E-20261218-blend-retune` | H-039 | 0.168053 | 0.422757 | inconclusive (nested weights ≤ H-038) |
| `E-20261218-short-activity` | H-040 | **0.170879** | **0.423265** | **accepted** (6ч/12ч activity + acceleration, Δ +0.0028) |
| `E-20261218-user-activity` | H-041 | 0.169831 | 0.423263 | rejected (user activity outside anchor hurt, Δ -0.0009) |
| `E-20261219-multiloss-catboost` | H-042 | 0.171248 | 0.423824 | inconclusive (QuerySoftMax/PairLogit/Pairwise: Δ +0.00037, CI пересекает 0) |
| `E-20261219-liveness-features` | H-043 | **0.172564** | 0.424154 | **accepted** (liveness: unique viewers/returns, окна 3ч/72ч/7д, Δ +0.0017) |
| `E-20261219-archive-msg-retrieval` | H-044 | 0.172032 | **0.436352** | **accepted** (архивные items как мосты + messaged seed, Δ NDCG +0.0012, Recall +0.0131) |
| `E-20261219-liveness-archive-retrieval` | H-045 | 0.172639 | 0.436874 | inconclusive (комбо H-043+H-044: NDCG в пределах шума, Recall +0.0127 значим) |
| `E-20261219-multicutoff` | H-046 | **0.175658** | 0.436122 | **accepted** (multi-cutoff обучение: Δ NDCG +0.0030, CI > 0) |
| `E-20261219-archive-retrieval-top100` | H-047 | 0.172449 | **0.443980** | inconclusive (пул top-150: Recall +0.0071 значим, NDCG в пределах шума) |
| `E-20261219-multicutoff-top150` | H-048 | **0.176040** | 0.444711 | **accepted** (multi-cutoff + top-150: лучший NDCG и Recall@100) |
| `E-20261219-multicutoff-top200` | H-049 | 0.175993 | **0.448368** | inconclusive (top-200: Recall +0.0037 значим, NDCG в пределах шума) |
| `E-20261219-recency-retrain` | H-050 | **0.155931*** | 0.384856* | **accepted** (holdout `T0=-24ч`: ΔNDCG +0.00168, CI > 0; финальные модели с отсечками до `-24ч`) |

\* Метрики `H-050` указаны на holdout `T0=-24ч` (baseline `H-048` там же —
`0.154254`/`0.384421`); на стандартной `T0=-96ч` лучший результат остаётся
`H-048` (`0.176040`/`0.444711`), но платформенный тест ближе по времени к
свежим отсечкам.

## Финальный инференс

`answer.csv` для `requests.parquet` сгенерирован финальным ранкером `H-050`
(свежий общий `S = 0`, 5 базовых источников + short24 RRF + архивно-messaged
retrieval top-100, short-graph, 6ч/12ч activity и liveness-признаки; ансамбль
`H-031` веса `0.5/0.25/1.0`; 161 признак; модели обучены на 7 отсечках
`-168/-144/-120/-96/-72/-48/-24ч` — вся доступная история до 0):

```bash
# 1) short24 RRF-кандидаты для тестовых запросов (S=0, веса exp=1.0 / i2i=0.5)
uv run python tools/build_short_source_ranking.py --requests requests.parquet --cutoff-hours 0 \
  --exp-weight 1.0 --i2i-weight 0.5 \
  --out artifacts/cluster_upload/short24_rrf_requests_top100.npz
# 2) архивно-messaged retrieval-кандидаты для тестовых запросов (S=0)
PYTHONPATH=src uv run python tools/build_archive_msg_ranking.py \
  --config configs/E-20261219-multicutoff-top150/config.py \
  --requests requests.parquet --cutoff-hours 0 \
  --out artifacts/cluster_upload/archive_msg_requests_top100.npz
# 3) объединить источники: top-50 short24 RRF + top-100 archive-msg (top-150)
uv run python tools/combine_extra_rankings.py \
  --primary artifacts/cluster_upload/short24_rrf_requests_top100.npz \
  --secondary artifacts/cluster_upload/archive_msg_requests_top100.npz \
  --top-primary 50 --top-secondary 100 \
  --out artifacts/cluster_upload/archive100_short50_rrf_requests_top150.npz
# 4) обучение финальных моделей H-050 на 7 отсечках (4 старые + -72/-48/-24)
PYTHONPATH=src uv run python tools/train_final_ranker.py \
  configs/E-20261219-recency-retrain/config.py --models-dir artifacts/models/h050_final \
  --multicutoff --base-cache artifacts/cluster_upload/h047_full161.parquet \
  --extra-cache=-72=artifacts/cluster_upload/h050_t72_full161.parquet \
  --extra-cache=-48=artifacts/cluster_upload/h050_t48_full161.parquet \
  --extra-cache=-24=artifacts/cluster_upload/h050_t24_full161.parquet --no-derived
# 5) инференс H-050 на requests.parquet
PYTHONPATH=src uv run python tools/evaluate_ranker.py \
  configs/E-20261219-recency-retrain/config.py \
  --infer-requests requests.parquet --test-cache cache/requests_h048_infer.parquet \
  --models-dir artifacts/models/h050_final --output answer.csv --top-out 10 \
  --set candidates.extra_ranking.path=artifacts/cluster_upload/archive100_short50_rrf_requests_top150.npz
uv run python tools/validate_answer.py answer.csv --requests requests.parquet --max-size-mb 5

# answer_extra.csv (539 тыс. запросов) — масштабируемый свежий эвристический инференс
uv run python tools/predict.py --output ""
uv run python tools/validate_answer.py answer_extra.csv --requests requests_extra.parquet
```

- `answer.csv` — 31 038 запросов, ~4,0 МБ, валиден (**H-050 ранкер**, `S = 0`, 2026-12-19);
- `answer_extra.csv` — 539 098 запросов, 69,65 МБ, валиден (свежий `S = 0`, recent-popularity 24ч);
- время полного эвристического прогона `predict.py` ~211 с; подробности — в `docs/production.md`.

Первый воспроизводимый baseline — популярность `view` в группе
`(microcat_id, region_id)` на снапшоте `T0 - 6ч`, top-100 кандидатов, top-10
ответ (эксперимент `E-20261216-baseline-popularity`, гипотеза `H-001`).

```bash
uv run python tools/evaluate_baseline.py configs/E-20261216-baseline-popularity/config.py
```

## Что нужно сдать в итоге

- `answer.csv` для `requests.parquet` (на Stepik, UTF-8, ≤ 5 МБ);
- `answer_extra.csv` для `requests_extra.parquet` (в репозиторий);
- код решения, инструкции воспроизведения, результаты офлайн-валидации
  (NDCG@10 и бонусный Recall@100 кандидатогенерации);
- `docs/production.md` — описание того, как система используется в проде.
