# Архитектура проекта

**Статус:** каркас; конкретные источники кандидатов, признаки и ранкер будут
определены после выбора направлений исследований.

## Принципы

1. **Эксперимент = конфиг, а не код.** Вся логика в `src/avito_i2i/`, эксперимент —
   папка `configs/E-YYYYMMDD-slug/` с `README.md` и `config.py`, наследующим
   `_base_/` или родительский эксперимент.
2. **Тяжёлое считается один раз.** Снапшоты item-статистик и i2i-графов
   строятся отдельным инструментом и версионируются в `artifacts/snapshots/`
   (или `$AVITO_WORK_DIR/snapshots/`).
3. **Один протокол оценки.** Исторические отсечки, фиксированный набор метрик
   (`NDCG@10`, `Recall@100`), парный бутстреп и срезы — см. `docs/validation.md`.
4. **В git только код, конфиги, тесты и компактные отчёты.** Данные, снапшоты,
   модели, логи и сабмиты — вне git.
5. **Анти-утечки как инвариант кода.** Все снапшоты и признаки принимают явный
   cutoff; признаки пользователя строятся по событиям до момента запроса.

## Структура кода

```text
src/avito_i2i/
├── core/
│   ├── paths.py          # AVITO_DATA_DIR / AVITO_WORK_DIR, пути запусков
│   ├── config.py         # загрузка config.py с наследованием и --set
│   └── registry.py       # реестры компонентов (источники, признаки, ранкеры)
├── data/                 # чтение parquet, схемы, компактные типы, утилиты каталога
├── snapshots/
│   ├── item_stats.py     # статистики объявлений на cutoff (окна 6ч/24ч/7д/28д)
│   ├── popularity.py     # ранги/популярность в группе и локации
│   └── i2i.py            # co-visitation граф на cutoff
├── candidates/
│   ├── sources/          # каждый источник кандидатов (anchor i2i, история, expansion, popularity)
│   ├── filters.py        # каталог, microcat+region, anchor, messaged, уникальность
│   └── union.py          # объединение, дедупликация, выбор top-K
├── features/             # признаки кандидатов и контекста запроса
├── ranking/
│   ├── heuristics.py     # простые baseline-скоринги
│   └── gbdt.py           # LightGBM/CatBoost ранкеры
├── validation/
│   ├── splits.py         # исторические запросы и цели для отсечки T0
│   ├── metrics.py        # NDCG@k, Recall@k, парный бутстреп
│   └── slices.py         # срезы по пулу, холодности, истории и т.д.
├── inference/
│   ├── predict.py        # батчевый инференс для requests / requests_extra
│   └── answer.py         # запись answer.csv / answer_extra.csv
└── tracking/             # frontmatter README, обновление HYPOTHESES.md
```

## Поток данных

```text
data/catalog.parquet ────────────────────────────────┐
data/history.parquet ──► snapshot builder (cutoff S) ─┼─► artifacts/snapshots/<version>/
                                                       │      item_stats, popularity, i2i graph
data/requests*.parquet ──► candidate generation ──────┘
                                   │
                                   ▼
                         candidates (top-K, source info)
                                   │
                                   ▼
                         features (item/anchor/hist/exp)
                                   │
                                   ▼
                         ranker / heuristic ─► top-10 ─► answer.csv / answer_extra.csv
```

## Версионирование снапшотов

У каждого снапшота должен быть манифест (`manifest.json`) с:

- `snapshot_id` и временем cutoff (`cutoff_us`);
- диапазонами истории и параметрами (окна, K, веса событий, версия кода);
- списком файлов и числами строк;
- контрольной суммой/датой сборки (достаточно commit hash + timestamp).

Эксперименты ссылаются на `snapshot_id` в конфиге, чтобы результат был
воспроизводим.

## CLI-инструменты

Планируемые точки входа в `tools/`:

- `build_snapshot.py` — собрать item-статистики/популярность/i2i-граф на cutoff;
- `build_validation.py` — сформировать исторические запросы и цели для `T0`;
- `evaluate.py` — посчитать NDCG@10 / Recall@100, CI и срезы;
- `train_ranker.py` — обучение ранкера на выбранных отсечках;
- `predict.py` — сгенерировать `answer.csv` / `answer_extra.csv`;
- `validate_answer.py` — проверить формат и ограничения ответа (уже реализован);
- `new_experiment.py`, `hypotheses.py` — ведение экспериментов (уже реализованы).

## Разделение стадий

1. **Кандидатогенерация** — быстрая, широкая, оптимизируется под `Recall@100`;
   источники кандидатов комбинируются, итог ограничивается top-100 (или больше,
   если это допускает бюджет).
2. **Ранжирование** — признаки кандидата, сортировка, top-10; оптимизируется под
   `NDCG@10`. Начинаем с эвристик, затем GBDT-ранкер, если он даёт прирост.
3. **Пост-фильтрация** — строгая проверка ограничений выдачи перед записью ответа.
