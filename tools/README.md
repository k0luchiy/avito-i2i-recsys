# tools — CLI-утилиты

| Инструмент | Назначение |
|---|---|
| `new_experiment.py` | создать `configs/E-YYYYMMDD-slug/` из шаблона и привязать к гипотезе |
| `hypotheses.py` | пересобрать/проверить таблицу в `HYPOTHESES.md` по README экспериментов |
| `validate_answer.py` | проверить `answer.csv` / `answer_extra.csv` на формат и ограничения выдачи |
| `evaluate_baseline.py` | оценить baseline `group_popularity` на исторической отсечке и обновить README/HYPOTHESES |
| `evaluate.py` | оценить одиночные источники кандидатов (`location_popularity`, `user_history`, `anchor_i2i`) + парный бутстреп с baseline |
| `evaluate_ranker.py` | собрать/закэшировать признаковый пул и оценить LightGBM/CatBoost-ранкер/ансамбль OOF (поддерживает `derived_features="v3"`, `short_activity_windows`, `liveness_features`) |
| `evaluate_blend_config.py` | локальная оценка блендов OOF-скоров на cluster-кэше (метрики, парный бутстреп, `per_query.parquet`) |
| `score_models_on_cache.py` | оценка сохранённых финальных моделей на произвольном кэше признаков (holdout/temporal drift, парный бутстреп) |
| `cluster_gbdt_ensemble.py` | OOF-обучение LightGBM/CatBoost моделей на кластере (numpy+pyarrow, `--only-model` для параллельного запуска по моделям) |
| `probe_new_retrieval.py` | зонд retrieval-источника по всему логу: архивные items, messaged seed, directed/session и degree-normalized графы |
| `build_archive_msg_ranking.py` | сборка top-K archive_msg_seed_expansion кандидатов для валидации/тестового `extra_ranking` |
| `combine_extra_rankings.py` | объединение двух extra_ranking npz (primary top-N + secondary top-M) |
| `slurm_h042_multiloss.sh`, `slurm_h043_liveness.sh`, `slurm_h044_retrieval.sh`, `slurm_h045_combined.sh`, `slurm_h046_multicutoff.sh`, `slurm_h047_archive100.sh`, `slurm_h048_multicutoff_top150.sh`, `slurm_h049_multicutoff_top200.sh` | примеры Slurm array-заданий для параллельного обучения 3 моделей |
| `slurm_h046_final.sh`, `slurm_h048_final.sh`, `slurm_h050_treat.sh`, `slurm_h050_final.sh` | финальное обучение ансамблей на multi-cutoff кэшах и holdout-проверка recency |
| `score_models_on_cache.py`, `slurm_score_h048_t24.sh` | оценка сохранённых финальных моделей на произвольном историческом кэше (temporal drift / holdout) |
| `build_multicutoff_caches.py`, `cluster_multicutoff_oof.py` | сборка train-кэшей на отсечках (`-168…-24ч`) и multi-cutoff OOF-обучение |
| `train_final_ranker.py` | обучение финальных моделей (`--multicutoff`, `--extra-cache CUTOFF=PATH`, `--base-cache`, `--no-derived`) |
| `evaluate_freshness.py` | сравнить свежесть снапшотов `T0-1ч` и `T0-6ч` на подвыборке |
| `predict.py` | масштабируемый эвристический батчевый инференс → `answer_extra.csv` (и smoke-ответы) |
| `svd_retrieval_cluster.py` | SVD-retrieval на причинном user-item снапшоте (запуск на CPU/GPU-узле кластера) |
| `slurm_svd_retrieval.sh` | пример Slurm-задания для `svd_retrieval_cluster.py` (`sbatch tools/slurm_svd_retrieval.sh`) |
