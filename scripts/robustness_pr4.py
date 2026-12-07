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
y = test["price_doc"].to_numpy()

# рассчитываем метрики
def metrics(pred_log):
    pred = np.expm1(pred_log)

    return {
        "RMSE_log": np.sqrt(
            np.mean((np.log1p(y) - pred_log)**2)
        ),
        "MAE_rub": np.mean(np.abs(y - pred)),
        "P15_pct": np.mean(
            np.abs(y - pred) / y <= 0.15
        ) * 100
    }

baseline = metrics(predictor.predict(X))

print("=== Исходные метрики ===")

for key, value in baseline.items():
    print(f"{key}: {value:.4f}")

# задаем параметры экспериментов
levels = [0.05, 0.10, 0.20, 0.30]
n_repeats = 10

rng = np.random.default_rng(42)

# выбираем непрерывные числовые признаки
noise_columns = [
    col for col in NUM_COLS
    if col not in ["is_investment", "num_room"]
]

rows = []

for experiment in ["noise", "missing"]:

    print(f"\n=== Эксперимент: {experiment} ===")

    rows.append({
        "experiment": experiment,
        "level_pct": 0,
        **baseline,
        "RMSE_std": 0,
        "RMSE_degradation_pct": 0
    })

    for level in levels:

        repeat_results = []

        for repeat in range(n_repeats):

            X_modified = X.copy()

            if experiment == "noise":

                # добавляем относительный гауссовский шум
                for col in noise_columns:

                    values = X_modified[col].to_numpy(
                        dtype=float
                    )

                    noise = rng.normal(
                        loc=0,
                        scale=level,
                        size=len(values)
                    )

                    modified = values * (1 + noise)

                    modified = np.clip(
                        modified, 0, None
                    )

                    if col == "floor_ratio":
                        modified = np.clip(modified, 0, 1)

                    X_modified[col] = modified

            else:

                # создаем случайные пропуски в числовых признаках
                for col in NUM_COLS:

                    mask = rng.random(len(X_modified)) < level

                    X_modified.loc[mask, col] = np.nan

                # заменяем отсутствующие категории
                for col in CAT_COLS:

                    mask = rng.random(len(X_modified)) < level

                    X_modified.loc[mask, col] = "missing"

            pred_log = predictor.predict(X_modified)

            repeat_results.append(metrics(pred_log))

        # усредняем результаты повторений
        result = pd.DataFrame(repeat_results)

        mean_values = result.mean().to_dict()

        degradation = (
            mean_values["RMSE_log"] / baseline["RMSE_log"] - 1
        ) * 100

        row = {
            "experiment": experiment,
            "level_pct": level * 100,
            **mean_values,
            "RMSE_std": result["RMSE_log"].std(ddof=1),
            "RMSE_degradation_pct": degradation
        }

        rows.append(row)

        print(f"\nУровень воздействия: {level*100:.0f}%")

        for key, value in row.items():
            if key not in ["experiment", "level_pct"]:
                print(f"{key}: {value:.4f}")

results = pd.DataFrame(rows)

# сохраняем таблицу результатов
results.to_csv(
    OUT / "robustness_results.csv",
    index=False
)

print("\n=== Итоговая таблица ===")
print(results.round(4).to_string(index=False))

# строим графики устойчивости модели
settings = [
    ("RMSE_log", "RMSE(log)", 0.50),
    ("MAE_rub", "MAE, млн руб.", 2),
    ("P15_pct", "P15, %", 40)
]

for experiment, title in [
    ("noise", "Устойчивость модели к шуму"),
    ("missing", "Устойчивость модели к пропускам")
]:

    subset = results[
        results["experiment"] == experiment
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    for ax, (metric, label, threshold) in zip(
        axes, settings
    ):

        values = subset[metric]

        if metric == "MAE_rub":
            values = values / 1e6

        ax.plot(
            subset["level_pct"],
            values,
            marker="o",
            linewidth=2,
            color="steelblue",
            label="Метрика модели"
        )

        ax.axhline(
            threshold,
            color="red",
            linestyle="--",
            label="Порог приемки"
        )

        ax.set_xlabel("Уровень воздействия, %")
        ax.set_ylabel(label)
        ax.set_xticks([0, 5, 10, 20, 30])
        ax.grid(alpha=0.25)
        ax.legend(fontsize=9)

    fig.suptitle(title, fontsize=15)
    fig.tight_layout()

    fig.savefig(
        FIG / f"pr4_robustness_{experiment}.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

print("\n=== Результаты сохранены ===")
print("docs/pr4/robustness_results.csv")
print("figures/pr4_robustness_noise.png")
print("figures/pr4_robustness_missing.png")
