from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from features import clean, add_features, NUM_COLS, CAT_COLS

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/pr4"
FIG = ROOT / "figures"

# загружаем данные и модель
test = clean(pd.read_csv(ROOT / "data/test_holdout_pr3.csv"))
test = test[test["price_doc"] > 0].reset_index(drop=True)

model = joblib.load(ROOT / "models/model_v1.joblib")
predictor = model[1:]

X = add_features(test.copy())[NUM_COLS + CAT_COLS]

# выбираем три наиболее важных признака
importance = pd.read_csv(OUT / "permutation_importance.csv")
top_features = importance.head(3)["feature"].tolist()

labels = {
    "full_sq": "Общая площадь, м²",
    "cafe_density_3000": "Среднее количество кафе в нескольких радиусах",
    "is_investment": "Тип сделки"
}

all_rows = []

for feature in top_features:

    # формируем сетку значений признака
    observed = X[feature].dropna()

    if observed.nunique() <= 10:
        grid = np.sort(observed.unique())
    else:
        grid = np.linspace(
            observed.quantile(0.05),
            observed.quantile(0.95),
            40
        )

    rows = []

    # изменяем один признак при сохранении остальных
    for value in grid:
        X_modified = X.copy()
        X_modified[feature] = value

        pred_log = predictor.predict(X_modified)
        pred_rub = np.expm1(pred_log)

        row = {
            "feature": feature,
            "value": value,
            "mean_prediction_log": pred_log.mean(),
            "mean_prediction_rub": pred_rub.mean()
        }

        rows.append(row)
        all_rows.append(row)

    result = pd.DataFrame(rows)

    # выводим результаты
    print(f"\n=== PDP: {feature} ===")
    print(result.round(4).to_string(index=False))

    first = result["mean_prediction_rub"].iloc[0]
    last = result["mean_prediction_rub"].iloc[-1]

    print(f"Начальный прогноз: {first:,.2f} руб.")
    print(f"Конечный прогноз: {last:,.2f} руб.")
    print(f"Изменение: {(last-first)/first*100:.2f}%")

    # строим график частичной зависимости
    plt.figure(figsize=(8, 5))

    plt.plot(
        result["value"],
        result["mean_prediction_rub"] / 1e6,
        color="steelblue",
        linewidth=2,
        marker="o",
        markersize=3
    )

    if feature == "is_investment":
        plt.xticks(
            [0, 1],
            ["OwnerOccupier", "Investment"]
        )

    plt.xlabel(labels.get(feature, feature))
    plt.ylabel("Средний прогноз стоимости, млн руб.")
    plt.title(f"График частичной зависимости: {feature}")
    plt.grid(alpha=0.25)
    plt.tight_layout()

    plt.savefig(
        FIG / f"pr4_pdp_{feature}.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close()

# сохраняем результаты
pd.DataFrame(all_rows).to_csv(
    OUT / "pdp_results.csv",
    index=False
)

print("\n=== Графики сохранены ===")

for path in sorted(FIG.glob("pr4_pdp_*.png")):
    print(path.name)

print("\nТаблица сохранена: docs/pr4/pdp_results.csv")
