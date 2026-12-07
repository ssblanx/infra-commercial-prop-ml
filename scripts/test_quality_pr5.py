from pathlib import Path
import numpy as np
import pandas as pd

from data_quality_pr4 import validate_batch

ROOT = Path(__file__).resolve().parents[1]

print("=== проверка требования n-04 ===")

# фиксируем генератор случайных чисел
rng = np.random.default_rng(42)

n = 1000

# формируем корректные характеристики объектов
full_sq = rng.integers(10, 301, size=n)

life_sq = np.floor(
    full_sq * rng.uniform(0.4, 0.8, size=n)
)

max_floor = rng.integers(1, 31, size=n)

floor = np.array([
    rng.integers(1, maximum + 1)
    for maximum in max_floor
])

# создаем контрольную выборку
df = pd.DataFrame({
    "id": np.arange(1000001, 1000001 + n),
    "timestamp": "2015-06-30",
    "full_sq": full_sq,
    "life_sq": life_sq,
    "floor": floor,
    "max_floor": max_floor,
    "build_year": rng.integers(1860, 2016, size=n),
    "state": rng.integers(1, 5, size=n),
    "price_doc": rng.integers(
        1000000, 50000001, size=n
    )
})

# проверяем допустимые граничные значения
df.loc[0, "full_sq"] = 10
df.loc[0, "life_sq"] = 10
df.loc[0, "price_doc"] = 1

df.loc[1, "full_sq"] = 300
df.loc[1, "life_sq"] = 300
df.loc[1, "price_doc"] = 50000000

df.loc[2, "floor"] = df.loc[2, "max_floor"]
df.loc[2, "build_year"] = 1860

# проверяем допустимые пропуски
df.loc[3, "build_year"] = np.nan
df.loc[4, "state"] = np.nan

# получаем идентификаторы существующих объектов
known_ids = set()

paths = [
    ROOT / "data/train_pr3.csv",
    ROOT / "data/test_holdout_pr3.csv"
]

paths.extend(
    sorted((ROOT / "data/incoming").glob("*.csv"))
)

for path in paths:
    ids = pd.read_csv(path, usecols=["id"])
    known_ids.update(ids["id"].dropna().astype(int))

assert not set(df["id"]).intersection(known_ids)

# запускаем существующий механизм валидации
accepted, summary, details, info = validate_batch(
    df.copy(),
    known_ids,
    "test_correct_records"
)

# рассчитываем долю ложных отклонений
false_rejected = n - len(accepted)

false_rejection_pct = false_rejected / n * 100

passed = false_rejection_pct <= 1

print("\n=== результаты проверки ===")
print("корректных записей:", n)
print("принято записей:", len(accepted))
print("ложно отклонено:", false_rejected)
print(
    f"доля ложных отклонений: "
    f"{false_rejection_pct:.4f}%"
)
print("допустимый порог: 1%")
print("результат n-04:", "PASS" if passed else "FAIL")

# сохраняем результаты эксперимента
result = pd.DataFrame([{
    "total_correct": n,
    "accepted": len(accepted),
    "false_rejected": false_rejected,
    "false_rejection_pct": false_rejection_pct,
    "threshold_pct": 1,
    "result": "PASS" if passed else "FAIL"
}])

result.to_csv(
    ROOT / "docs/pr5/test_quality_results.csv",
    index=False
)

df.to_csv(
    ROOT / "docs/pr5/test_quality_dataset.csv",
    index=False
)

print("результаты сохранены")
print("основная база данных не изменена")

assert passed, "требование n-04 не выполнено"
