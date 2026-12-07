from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_squared_error
from features import clean, add_features, NUM_COLS, CAT_COLS

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/pr4"
FIG = ROOT / "figures"

# загружаем тестовую выборку и обученную модель
test = clean(pd.read_csv(ROOT / "data/test_holdout_pr3.csv"))
test = test[test["price_doc"] > 0].reset_index(drop=True)

model = joblib.load(ROOT / "models/model_v1.joblib")

# формируем признаки и целевую переменную
X = add_features(test.copy())[NUM_COLS + CAT_COLS]
y = np.log1p(test["price_doc"].to_numpy())

# отделяем предобработку и модель от создания признаков
predictor = model[1:]

# проверяем совпадение прогнозов
original_pred = model.predict(test)
new_pred = predictor.predict(X)

assert np.allclose(original_pred, new_pred), "Прогнозы не совпадают"

print("=== Проверка модели ===")
print("Количество объектов:", len(X))
print("Количество признаков:", X.shape[1])
print("Прогнозы совпадают")
print(f"Исходный RMSE(log): {np.sqrt(mean_squared_error(y, new_pred)):.4f}")

# рассчитываем важность признаков
print("\nРасчет permutation importance...")

result = permutation_importance(
    predictor,
    X,
    y,
    scoring="neg_root_mean_squared_error",
    n_repeats=15,
    random_state=42,
    n_jobs=1
)

importance = pd.DataFrame({
    "feature": X.columns,
    "importance_mean": result.importances_mean,
    "importance_std": result.importances_std
}).sort_values("importance_mean", ascending=False)

importance = importance.reset_index(drop=True)

print("\n=== Важность признаков ===")
print(importance.round(6).to_string(index=False))

print("\n=== Три наиболее важных признака ===")
print(importance.head(3).to_string(index=False))

# строим график важности признаков
plot_data = importance.sort_values("importance_mean")

plt.figure(figsize=(10, 9))

plt.barh(
    plot_data["feature"],
    plot_data["importance_mean"],
    xerr=plot_data["importance_std"],
    color="steelblue",
    alpha=0.85,
    capsize=3
)

plt.axvline(0, color="black", linewidth=0.8)
plt.xlabel("Увеличение RMSE(log) при перемешивании признака")
plt.ylabel("Признак")
plt.title("Важность признаков методом Permutation Importance")
plt.grid(axis="x", alpha=0.2)
plt.tight_layout()

plt.savefig(
    FIG / "pr4_permutation_importance.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close()

# сохраняем результаты
importance.to_csv(
    OUT / "permutation_importance.csv",
    index=False
)

print("\nРезультаты сохранены:")
print("docs/pr4/permutation_importance.csv")
print("figures/pr4_permutation_importance.png")
