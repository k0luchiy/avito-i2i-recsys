_base_ = ["../_base_/data.py", "../_base_/validation.py"]

experiment = dict(
    id="E-YYYYMMDD-slug",
    hypothesis="H-XXX",
    owner="",
    seed=42,
    baseline=None,
    status="planned",
    decision=None,
)

# Ниже — только отличия от базового/родительского конфига.
# Пример:
# candidates = dict(anchor_i2i=dict(window_hours=168, max_neighbors=100))
# ranking = dict(kind="heuristic")
