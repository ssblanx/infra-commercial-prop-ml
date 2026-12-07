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
train = clean(pd.read_csv(ROOT / "data/train_pr3.csv"))
test = clean(pd.read_csv(ROOT / "data/test_holdout_pr3.csv"))

train = train[train["price_doc"] > 0].reset_index(drop=True)
test = test[test["price_doc"] > 0].reset_index(drop=True)

model = joblib.load(ROOT / "models/model_v1.joblib")
predictor = model[1:]

columns = NUM_COLS + CAT_COLS

X_train = add_features(train.copy())[columns]
X_test = add_features(test.copy())[columns]

actual = test["price_doc"].to_numpy()
predicted = np.expm1(predictor.predict(X_test))

relative_error = np.abs(actual - predicted) / actual

# выбираем точный и ошибочный прогнозы
good_idx = int(np.argmin(relative_error))
bad_idx = int(np.argmax(relative_error))

cases = {
    "accurate": good_idx,
    "inaccurate": bad_idx
}

rng = np.random.default_rng(42)

# выбираем фоновые объекты из обучающей выборки
n_permutations = 256
background = X_train.iloc[
    rng.choice(len(X_train), n_permutations, replace=False)
].reset_index(drop=True)

orders = [
    rng.permutation(len(columns))
    for _ in range(n_permutations)
]

base_predictions = np.expm1(predictor.predict(background))
base_value = base_predictions.mean()

all_rows = []
case_rows = []

for name, idx in cases.items():

    obj = X_test.iloc[idx]
    contributions = np.zeros(len(columns))

    # рассчитываем вклады признаков по случайным перестановкам
    current = background.copy()
    previous = base_predictions.copy()

    for step in range(len(columns)):

        for row_idx, order in enumerate(orders):
            feature_idx = order[step]
            current.iat[row_idx, feature_idx] = obj.iloc[feature_idx]

        new_predictions = np.expm1(
            predictor.predict(current)
        )

        delta = new_predictions - previous

        for row_idx, order in enumerate(orders):
            contributions[order[step]] += delta[row_idx]

        previous = new_predictions

    contributions /= n_permutations

    # проверяем сумму вкладов
    reconstructed = base_value + contributions.sum()

    assert np.isclose(
        reconstructed,
        predicted[idx],
        atol=1
    ), "Сумма вкладов не совпадает с прогнозом"

    result = pd.DataFrame({
        "feature": columns,
        "value": obj.to_numpy(),
        "contribution_rub": contributions
    })

    result["abs_contribution"] = np.abs(
        result["contribution_rub"]
    )

    result = result.sort_values(
        "abs_contribution",
        ascending=False
    )

    print(f"\n=== {name} ===")
    print("ID:", test.iloc[idx]["id"])
    print("Район:", test.iloc[idx]["sub_area"])
    print("Тип сделки:", test.iloc[idx]["product_type"])
    print(f"Фактическая цена: {actual[idx]:,.2f} руб.")
    print(f"Прогноз: {predicted[idx]:,.2f} руб.")
    print(f"Относительная ошибка: {relative_error[idx]*100:.4f}%")
    print(f"Базовый прогноз: {base_value:,.2f} руб.")
    print(f"Сумма вкладов: {contributions.sum():,.2f} руб.")
    print(f"Восстановленный прогноз: {reconstructed:,.2f} руб.")

    print("\nВклады признаков:")
    print(result.round(4).to_string(index=False))

    case_rows.append({
        "case": name,
        "id": test.iloc[idx]["id"],
        "actual": actual[idx],
        "predicted": predicted[idx],
        "relative_error_pct": relative_error[idx]*100,
        "base_value": base_value
    })

    result["case"] = name
    result["id"] = test.iloc[idx]["id"]
    all_rows.append(result)

    # строим график вкладов признаков
    plot_data = result.head(10).sort_values(
        "contribution_rub"
    )

    colors = [
        "steelblue" if value > 0 else "indianred"
        for value in plot_data["contribution_rub"]
    ]

    plt.figure(figsize=(10, 6))

    plt.barh(
        plot_data["feature"],
        plot_data["contribution_rub"] / 1e6,
        color=colors
    )

    plt.axvline(0, color="black", linewidth=0.8)
    plt.xlabel("Вклад в прогноз, млн руб.")
    plt.ylabel("Признак")

    title = (
        "Точный прогноз"
        if name == "accurate"
        else "Ошибочный прогноз"
    )

    plt.title(
        f"{title}: объект {test.iloc[idx]['id']}\n"
        f"Факт: {actual[idx]/1e6:.2f} млн руб. | "
        f"Прогноз: {predicted[idx]/1e6:.2f} млн руб."
    )

    plt.grid(axis="x", alpha=0.2)
    plt.tight_layout()

    plt.savefig(
        FIG / f"pr4_local_{name}.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close()

# сохраняем результаты
pd.concat(all_rows, ignore_index=True).to_csv(
    OUT / "local_explanations.csv",
    index=False
)

pd.DataFrame(case_rows).to_csv(
    OUT / "local_cases.csv",
    index=False
)

print("\n=== Результаты сохранены ===")
print("docs/pr4/local_explanations.csv")
print("docs/pr4/local_cases.csv")
print("figures/pr4_local_accurate.png")
print("figures/pr4_local_inaccurate.png")
