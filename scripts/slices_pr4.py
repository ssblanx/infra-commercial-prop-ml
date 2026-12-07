from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from features import clean, add_features

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/pr4"
FIG = ROOT / "figures"

test = clean(pd.read_csv(ROOT / "data/test_holdout_pr3.csv"))
test = test[test["price_doc"] > 0].copy()
test = add_features(test)

predictions = pd.read_csv(OUT / "test_predictions.csv")

df = test.merge(
    predictions[["id", "actual", "predicted"]],
    on="id",
    validate="one_to_one"
)

# Сегментация по стоимости
df["price_segment"] = pd.cut(
    df["actual"],
    bins=[0, 5e6, 10e6, 15e6, np.inf],
    labels=["До 5 млн", "5-10 млн", "10-15 млн", "Свыше 15 млн"],
    include_lowest=True
)

# Сегментация по площади
df["area_segment"] = pd.cut(
    df["full_sq"],
    bins=[0, 40, 60, 90, np.inf],
    labels=["До 40 м2", "40-60 м2", "60-90 м2", "Свыше 90 м2"],
    include_lowest=True
)

# Сегментация по удаленности от центра
df["distance_segment"] = pd.cut(
    df["dist_to_center"],
    bins=[0, 5, 10, 20, np.inf],
    labels=["До 5 км", "5-10 км", "10-20 км", "Свыше 20 км"],
    include_lowest=True
)

segments = {
    "price_segment": "Стоимость недвижимости",
    "area_segment": "Площадь недвижимости",
    "distance_segment": "Удаленность от центра",
    "product_type": "Тип сделки"
}

def calculate_metrics(group):
    actual = group["actual"].to_numpy()
    pred = group["predicted"].to_numpy()
    error = actual - pred

    return {
        "N": len(group),
        "RMSE_log": np.sqrt(
            np.mean((np.log1p(actual) - np.log1p(pred))**2)
        ),
        "MAE_rub": np.mean(np.abs(error)),
        "P15_pct": np.mean(
            np.abs(error) / actual <= 0.15
        ) * 100,
        "Mean_residual_rub": np.mean(error),
        "Underprediction_pct": np.mean(error > 0) * 100
    }

all_rows = []

for column, title in segments.items():
    print(f"\n=== {title} ===")

    rows = []

    values = df[column].astype(object).fillna("Нет данных")

    for name, group in df.groupby(values, sort=False):
        row = {
            "feature": column,
            "segment": str(name),
            **calculate_metrics(group)
        }
        rows.append(row)
        all_rows.append(row)

    result = pd.DataFrame(rows)

    print(
        result.drop(columns="feature")
        .round(4)
        .to_string(index=False)
    )

    # Графики метрик по сегментам
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    settings = [
        ("RMSE_log", "RMSE(log)", 0.50),
        ("MAE_rub", "MAE, млн руб.", 2),
        ("P15_pct", "P15, %", 40)
    ]

    for ax, (metric, label, threshold) in zip(axes, settings):
        values = result[metric]

        if metric == "MAE_rub":
            values = values / 1e6

        bars = ax.bar(
            result["segment"],
            values,
            color="steelblue"
        )

        ax.axhline(
            threshold,
            color="red",
            linestyle="--",
            label="Порог приемки"
        )

        ax.bar_label(bars, fmt="%.2f", fontsize=9)
        ax.set_ylabel(label)
        ax.tick_params(axis="x", rotation=30)
        ax.grid(axis="y", alpha=0.2)
        ax.legend(fontsize=9)
        ax.margins(y=0.15)

    fig.suptitle(title, fontsize=15)
    fig.tight_layout()

    fig.savefig(
        FIG / f"pr4_slice_{column}.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

pd.DataFrame(all_rows).to_csv(
    OUT / "slice_metrics.csv",
    index=False
)

print("\n=== Общие метрики ===")
for key, value in calculate_metrics(df).items():
    print(f"{key}: {value:.4f}")

print("\n=== Графики сохранены ===")
for path in sorted(FIG.glob("pr4_slice_*.png")):
    print(path.name)

print("\nТаблица сохранена: docs/pr4/slice_metrics.csv")
