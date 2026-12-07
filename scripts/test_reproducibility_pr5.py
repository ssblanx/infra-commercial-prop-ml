from pathlib import Path
import hashlib
import json
import time

import joblib
import numpy as np
import pandas as pd

from sklearn.base import clone

from features import clean
from metrics import calculate_metrics

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
DOCS = ROOT / "docs/pr5"

started = time.perf_counter()

print("=== проверка требования n-05 ===")

# загружаем информацию об активной модели
current_path = MODELS / "current.json"

current_before = current_path.read_bytes()
current = json.loads(current_before)

model_path = MODELS / current["model_file"]

hash_before = hashlib.sha256(
    model_path.read_bytes()
).hexdigest()

print("активная модель:", current["version"])

# загружаем одинаковые данные
train = clean(
    pd.read_csv(ROOT / "data/train_pr3.csv")
)

test = clean(
    pd.read_csv(ROOT / "data/test_holdout_pr3.csv")
)

train = train[
    train["price_doc"].notna()
    & (train["price_doc"] > 0)
].copy()

test = test[
    test["price_doc"].notna()
    & (test["price_doc"] > 0)
].copy()

y_train = np.log1p(
    train["price_doc"].to_numpy()
)

y_test = test["price_doc"].to_numpy()

print("обучающих объектов:", len(train))
print("тестовых объектов:", len(test))

# проверяем повторную загрузку сохраненной модели
print("\n=== проверка повторного прогнозирования ===")

model_1 = joblib.load(model_path)
model_2 = joblib.load(model_path)

pred_1 = model_1.predict(test)
pred_2 = model_2.predict(test)

prediction_equal = np.array_equal(
    pred_1, pred_2
)

prediction_difference = float(
    np.max(np.abs(pred_1 - pred_2))
)

print(
    "прогнозы идентичны:",
    "да" if prediction_equal else "нет"
)

print(
    "максимальное различие:",
    prediction_difference
)

# создаем два независимых экземпляра модели
print("\n=== проверка повторного обучения ===")

first = clone(model_1)
second = clone(model_1)

random_states = {
    key: value
    for key, value in first.get_params().items()
    if key.endswith("random_state")
}

print("параметры random_state:", random_states)

assert random_states
assert all(
    value == 42
    for value in random_states.values()
)

# обучаем первый экземпляр
t1 = time.perf_counter()

first.fit(train, y_train)

first_seconds = time.perf_counter() - t1

# обучаем второй экземпляр
t2 = time.perf_counter()

second.fit(train, y_train)

second_seconds = time.perf_counter() - t2

# сравниваем прогнозы
first_predictions = first.predict(test)
second_predictions = second.predict(test)

training_equal = np.array_equal(
    first_predictions,
    second_predictions
)

training_difference = float(
    np.max(
        np.abs(
            first_predictions - second_predictions
        )
    )
)

print(
    f"время первого обучения: "
    f"{first_seconds:.4f} с"
)

print(
    f"время второго обучения: "
    f"{second_seconds:.4f} с"
)

print(
    "прогнозы после обучения идентичны:",
    "да" if training_equal else "нет"
)

print(
    "максимальное различие:",
    training_difference
)

# сравниваем показатели качества
first_metrics = calculate_metrics(
    y_test,
    first_predictions
)

second_metrics = calculate_metrics(
    y_test,
    second_predictions
)

comparison = pd.DataFrame({
    "first_run": first_metrics,
    "second_run": second_metrics
})

comparison["difference"] = (
    comparison["first_run"]
    - comparison["second_run"]
).abs()

metrics_equal = bool(
    (comparison["difference"] == 0).all()
)

print("\n=== сравнение метрик ===")

print(comparison.to_string())

# проверяем сохранность активной модели
hash_after = hashlib.sha256(
    model_path.read_bytes()
).hexdigest()

model_unchanged = hash_before == hash_after

pointer_unchanged = (
    current_before == current_path.read_bytes()
)

print("\n=== проверка сохранности модели ===")

print(
    "файл активной модели не изменен:",
    "да" if model_unchanged else "нет"
)

print(
    "указатель активной модели не изменен:",
    "да" if pointer_unchanged else "нет"
)

# формируем итоговые результаты
checks = {
    "prediction_equal": bool(prediction_equal),
    "training_equal": bool(training_equal),
    "metrics_equal": metrics_equal,
    "model_unchanged": model_unchanged,
    "pointer_unchanged": pointer_unchanged
}

passed = all(checks.values())

comparison.to_csv(
    DOCS / "test_reproducibility_metrics.csv"
)

pd.DataFrame([
    {
        "check": key,
        "result": "PASS" if value else "FAIL"
    }
    for key, value in checks.items()
]).to_csv(
    DOCS / "test_reproducibility_results.csv",
    index=False
)

print("\n=== итог проверки ===")

for key, value in checks.items():
    print(key, "PASS" if value else "FAIL")

print(
    "результат n-05:",
    "PASS" if passed else "FAIL"
)

print(
    f"общее время: "
    f"{time.perf_counter() - started:.4f} с"
)

print("результаты сохранены")
print("основная база данных не использовалась")

assert passed, "требование n-05 не выполнено"
