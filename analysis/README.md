# analysis

Каталог для воспроизводимого EDA и анализа ошибок (скрипты и компактные отчёты).

Планируемые разделы:

- профилирование каталога, истории и запросов;
- распределение целей на исторических отсечках (частота, типы, локации);
- анализ ошибок кандидатогенерации (Recall@100) и ранжирования (NDCG@10);
- срезы по холодности, длине истории, размеру пула, локации, микрокатегории.

Тяжёлые промежуточные данные и графики хранить в `artifacts/` (вне git);
в `analysis/` — только скрипты и компактные текстовые/json-отчёты.

## Отчёты

- [`survivorship_bias.md`](survivorship_bias.md) — доля целей `(T0, T0+24ч]`,
  потерянных из-за отсутствия объявления в `catalog.parquet` на `t=0`, по
  отсечкам `-168…-24ч` (`tools/diagnose_survivorship.py`).
- [`self_leak_s_t0.md`](self_leak_s_t0.md) — масштаб событий самого
  пользователя в `(anchor_view_offset_us, T0]`, попадающих в глобальные
  снапшоты `S=T0` (`tools/diagnose_self_leak.py`).
- [`extra_sources.md`](extra_sources.md) — потеря ранга/скора `archive_msg`
  при старой склейке с `short24 RRF` в один `shortsrc`
  (`tools/diagnose_extra_sources.py`, baseline-файлы `H-047`).
- [`extra_sources_v2.md`](extra_sources_v2.md) — те же метрики после
  intent-priority графов и `anchor_seed_weight=3.0` (`short24/archive v2`).
