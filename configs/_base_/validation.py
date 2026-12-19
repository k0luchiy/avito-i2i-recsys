# Базовые параметры исторической валидации и метрик (см. docs/validation.md).

validation = dict(
    # Окно запросов: последний view по паре (user, anchor) в (T0 - window, T0].
    request_window_hours=6,
    # Горизонт целей: first_text_message в (T0, T0 + horizon].
    target_horizon_hours=24,
    target_event_type="first_text_message",
    # Метрики.
    ndcg_k=10,
    recall_k=100,
    # Парный бутстреп.
    bootstrap_samples=2000,
    bootstrap_seed=42,
    # Конкретные отсечки для train/validation будут выбраны в экспериментах.
    cutoff_hours=None,
)
