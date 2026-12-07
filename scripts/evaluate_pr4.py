from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.linear_model import Ridge
from features import clean, make_pipeline

ROOT = Path(__file__).resolve().parents[1]

train = clean(pd.read_csv(ROOT / "data/train_pr3.csv"))
test = clean(pd.read_csv(ROOT / "data/test_holdout_pr3.csv"))

train = train[train["price_doc"] > 0].reset_index(drop=True)
test = test[test["price_doc"] > 0].reset_index(drop=True)

y_train = train["price_doc"].to_numpy()
y_test = test["price_doc"].to_numpy()
y_log = np.log1p(y_test)

print("=== Размеры выборок после очистки ===")
print("Train:", len(train))
print("Test:", len(test))
print("Период train:", train["timestamp"].min(), train["timestamp"].max())
print("Период test:", test["timestamp"].min(), test["timestamp"].max())

# Загрузка итоговой модели
model = joblib.load(ROOT / "models/model_v1.joblib")
pred_gb = model.predict(test)

# Вторая лучшая модель
ridge = make_pipeline(Ridge(alpha=50))
ridge.fit(train, np.log1p(y_train))
pred_ridge = ridge.predict(test)

# Базовое решение 1
pred_median = np.full(len(test), np.median(np.log1p(y_train)))

# Базовое решение 2
sq_train = train["full_sq"].to_numpy()
sq_test = test["full_sq"].to_numpy()

price_per_sqm = np.nanmedian(y_train / sq_train)
sq_test = np.where(np.isnan(sq_test), np.nanmedian(sq_train), sq_test)
pred_rule = np.log1p(np.clip(sq_test * price_per_sqm, 1, None))

predictions = {
    "Median": pred_median,
    "Price_per_sqm": pred_rule,
    "Ridge": pred_ridge,
    "Gradient_boosting": pred_gb
}

def metrics(actual, pred_log):
    pred = np.expm1(pred_log)
    rmse = np.sqrt(np.mean((np.log1p(actual) - pred_log)**2))
    mae = np.mean(np.abs(actual - pred))
    p15 = np.mean(np.abs(actual - pred) / actual <= 0.15) * 100
    return np.array([rmse, mae, p15])

rng = np.random.default_rng(42)
n_boot = 2000
indices = rng.integers(0, len(test), size=(n_boot, len(test)))

rows = []
boot_results = {}

print("\n=== Метрики на тестовой выборке ===")

for name, pred in predictions.items():
    values = metrics(y_test, pred)

    boot = np.array([
        metrics(y_test[idx], pred[idx])
        for idx in indices
    ])

    boot_results[name] = boot
    lower, upper = np.percentile(boot, [2.5, 97.5], axis=0)

    print(f"\n{name}")
    for i, label in enumerate(["RMSE(log)", "MAE (rub)", "P15 (%)"]):
        print(f"{label}: {values[i]:.4f}")
        print(f"95% CI: [{lower[i]:.4f}; {upper[i]:.4f}]")

        rows.append({
            "model": name,
            "metric": label,
            "value": values[i],
            "ci_lower": lower[i],
            "ci_upper": upper[i]
        })

# Сравнение с кросс-валидацией
cv_scores = {
    "Median": 0.5695,
    "Price_per_sqm": 0.5375,
    "Ridge": 0.4740,
    "Gradient_boosting": 0.4630
}

print("\n=== Сравнение CV и Test ===")
for name, pred in predictions.items():
    test_rmse = metrics(y_test, pred)[0]
    cv = cv_scores[name]
    print(f"{name}: CV={cv:.4f}, Test={test_rmse:.4f}, "
          f"Difference={test_rmse-cv:+.4f}")

# Парный бутстреп разности RMSE
diff = boot_results["Ridge"][:, 0] - boot_results["Gradient_boosting"][:, 0]
lo, hi = np.percentile(diff, [2.5, 97.5])

print("\n=== Сравнение Ridge и Gradient Boosting ===")
print(f"Разность RMSE (Ridge - GB): "
      f"{metrics(y_test, pred_ridge)[0] - metrics(y_test, pred_gb)[0]:.4f}")
print(f"95% CI разности: [{lo:.4f}; {hi:.4f}]")

if lo > 0:
    print("Gradient Boosting статистически значимо лучше Ridge")
elif hi < 0:
    print("Ridge статистически значимо лучше Gradient Boosting")
else:
    print("Статистически значимое различие не обнаружено")

# Проверка критериев приемки
rmse, mae, p15 = metrics(y_test, pred_gb)
base_rmse = metrics(y_test, pred_rule)[0]
improvement = (base_rmse - rmse) / base_rmse * 100

print("\n=== Проверка критериев приемки ===")
checks = [
    ("RMSE <= 0.50", rmse <= 0.50),
    ("MAE <= 2000000", mae <= 2000000),
    ("P15 >= 40%", p15 >= 40),
    ("Улучшение >= 10%", improvement >= 10)
]

for label, passed in checks:
    print(label, ":", "PASS" if passed else "FAIL")

print(f"Улучшение относительно базового решения: {improvement:.2f}%")

# Сохранение результатов
out = ROOT / "docs" / "pr4"
out.mkdir(parents=True, exist_ok=True)

pd.DataFrame(rows).to_csv(out / "test_metrics.csv", index=False)

pd.DataFrame({
    "id": test["id"],
    "actual": y_test,
    "predicted": np.expm1(pred_gb),
    "predicted_ridge": np.expm1(pred_ridge),
    "residual": y_test - np.expm1(pred_gb)
}).to_csv(out / "test_predictions.csv", index=False)

print("\nРезультаты сохранены в docs/pr4/")
