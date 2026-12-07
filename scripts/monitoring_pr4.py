from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import time

from features import clean, add_features

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/pr4"
FIG = ROOT / "figures"

# загружаем обученную модель и исторические данные
model = joblib.load(ROOT / "models/model_v1.joblib")

train = clean(pd.read_csv(ROOT / "data/train_pr3.csv"))
train = train[train["price_doc"] > 0].copy()

test = clean(pd.read_csv(ROOT / "data/test_holdout_pr3.csv"))
test = test[test["price_doc"] > 0].copy()

reference = add_features(train.copy())

# выбираем наиболее важные признаки
importance = pd.read_csv(OUT / "permutation_importance.csv")
top_features = importance.head(5)["feature"].tolist()

# рассчитываем метрики качества
def metrics(actual, pred_log):

    pred = np.expm1(pred_log)

    return {
        "RMSE_log": np.sqrt(
            np.mean((np.log1p(actual) - pred_log)**2)
        ),
        "MAE_rub": np.mean(np.abs(actual - pred)),
        "P15_pct": np.mean(
            np.abs(actual - pred) / actual <= 0.15
        ) * 100,
        "Mean_residual_rub": np.mean(actual - pred)
    }

# рассчитываем базовые метрики
median_price = np.median(np.log1p(train["price_doc"]))

median_sqm = np.nanmedian(
    train["price_doc"] / train["full_sq"]
)

median_area = train["full_sq"].median()

def baseline_metrics(df):

    actual = df["price_doc"].to_numpy()

    area = df["full_sq"].fillna(median_area).to_numpy()

    pred_rule = np.log1p(
        np.clip(area * median_sqm, 1, None)
    )

    pred_median = np.full(len(df), median_price)

    rmse_rule = metrics(actual, pred_rule)["RMSE_log"]
    rmse_median = metrics(actual, pred_median)["RMSE_log"]

    return min(rmse_rule, rmse_median)

# рассчитываем psi с отдельной категорией пропусков
def calculate_psi(ref, current, bins=10):

    ref = pd.to_numeric(ref, errors="coerce")
    current = pd.to_numeric(current, errors="coerce")

    ref = ref.replace([np.inf, -np.inf], np.nan)
    current = current.replace([np.inf, -np.inf], np.nan)

    if ref.dropna().empty:
        return np.nan

    if ref.dropna().nunique() <= 10:

        categories = sorted(
            set(ref.dropna()) | set(current.dropna())
        )

        ref_counts = [
            (ref == value).sum()
            for value in categories
        ]

        current_counts = [
            (current == value).sum()
            for value in categories
        ]

    else:

        edges = np.unique(
            np.quantile(
                ref.dropna(),
                np.linspace(0, 1, bins + 1)
            )
        )

        edges[0] = -np.inf
        edges[-1] = np.inf

        ref_counts = np.histogram(
            ref.dropna(), bins=edges
        )[0].tolist()

        current_counts = np.histogram(
            current.dropna(), bins=edges
        )[0].tolist()

    ref_counts.append(ref.isna().sum())
    current_counts.append(current.isna().sum())

    # добавляем сглаживание для пустых интервалов
    ref_counts = np.array(ref_counts, dtype=float) + 0.5
    current_counts = np.array(current_counts, dtype=float) + 0.5

    p = ref_counts / ref_counts.sum()
    q = current_counts / current_counts.sum()

    return np.sum((q - p) * np.log(q / p))


def drift_status(psi):

    if np.isnan(psi):
        return "UNAVAILABLE"

    if psi < 0.10:
        return "STABLE"

    if psi < 0.25:
        return "WARNING"

    return "CRITICAL"


# определяем исходное качество на тестовой выборке
test_metrics = metrics(
    test["price_doc"].to_numpy(),
    model.predict(test)
)

reference_rmse = test_metrics["RMSE_log"]

print("=== Исходные метрики ===")

for key, value in test_metrics.items():
    print(f"{key}: {value:.4f}")

quality = pd.read_csv(
    OUT / "quality_batches_summary.csv"
).set_index("batch")

metric_rows = []
drift_rows = []

# обрабатываем новые батчи
for path in sorted(
    (OUT / "validated_batches").glob("batch_*.csv")
):

    start = time.perf_counter()

    df = pd.read_csv(path)

    if df.empty:
        print(f"{path.stem}: батч отклонен")
        continue

    df = clean(df)
    df = df[df["price_doc"] > 0].copy()

    actual = df["price_doc"].to_numpy()
    pred_log = model.predict(df)

    result = metrics(actual, pred_log)

    baseline_rmse = baseline_metrics(df)

    improvement = (
        1 - result["RMSE_log"] / baseline_rmse
    ) * 100

    degradation = (
        result["RMSE_log"] / reference_rmse - 1
    ) * 100

    print(f"\n=== {path.stem} ===")
    print("Начало периода:", df["timestamp"].min())
    print("Конец периода:", df["timestamp"].max())
    print("Количество объектов:", len(df))

    for key, value in result.items():
        print(f"{key}: {value:.4f}")

    print(f"RMSE baseline: {baseline_rmse:.4f}")
    print(f"Улучшение относительно baseline: {improvement:.2f}%")
    print(f"Деградация RMSE: {degradation:.2f}%")

    # проверяем критерии приемки
    checks = {
        "RMSE": result["RMSE_log"] <= 0.50,
        "MAE": result["MAE_rub"] <= 2_000_000,
        "P15": result["P15_pct"] >= 40,
        "Baseline": improvement >= 10,
        "Degradation": degradation <= 10
    }

    print("\nКритерии приемки:")

    for key, passed in checks.items():
        print(key, "PASS" if passed else "FAIL")

    # рассчитываем дрейф признаков
    current = add_features(df.copy())
    statuses = []

    print("\nPSI признаков:")

    for feature in top_features:

        psi = calculate_psi(
            reference[feature],
            current[feature]
        )

        status = drift_status(psi)
        statuses.append(status)

        print(f"{feature}: {psi:.4f} — {status}")

        drift_rows.append({
            "batch": path.stem,
            "feature": feature,
            "PSI": psi,
            "status": status
        })

    # определяем итоговый статус мониторинга
    if not all(checks.values()) or "CRITICAL" in statuses:
        status = "CRITICAL"
    elif "WARNING" in statuses or "UNAVAILABLE" in statuses:
        status = "WARNING"
    else:
        status = "STABLE"

    elapsed = time.perf_counter() - start

    print(f"\nВремя обработки: {elapsed:.3f} сек.")
    print("Статус мониторинга:", status)

    metric_rows.append({
        "batch": path.stem,
        "date_start": df["timestamp"].min(),
        "date_end": df["timestamp"].max(),
        "N": len(df),
        **result,
        "baseline_RMSE": baseline_rmse,
        "improvement_pct": improvement,
        "degradation_pct": degradation,
        "invalid_pct": quality.loc[path.stem, "invalid_pct"],
        "coverage_pct": (
            len(df) / quality.loc[path.stem, "total_rows"] * 100
        ),
        "processing_seconds": elapsed,
        "status": status
    })

results = pd.DataFrame(metric_rows)
drift = pd.DataFrame(drift_rows)

# сохраняем результаты мониторинга
results.to_csv(
    OUT / "monitoring_metrics.csv",
    index=False
)

drift.to_csv(
    OUT / "monitoring_psi.csv",
    index=False
)

print("\n=== Итоговые метрики батчей ===")
print(results.round(4).to_string(index=False))

print("\n=== Сводная таблица PSI ===")
print(
    drift.pivot(
        index="feature",
        columns="batch",
        values="PSI"
    ).round(4).to_string()
)

# строим графики изменения качества модели
fig, axes = plt.subplots(2, 2, figsize=(13, 9))

settings = [
    ("RMSE_log", "RMSE(log)", 0.50),
    ("MAE_rub", "MAE, млн руб.", 2),
    ("P15_pct", "P15, %", 40),
    ("degradation_pct", "Деградация RMSE, %", 10)
]

for ax, (metric, label, threshold) in zip(
    axes.ravel(), settings
):

    values = results[metric].tolist()

    initial = (
        0 if metric == "degradation_pct"
        else test_metrics[metric]
    )

    values = [initial] + values

    if metric == "MAE_rub":
        values = np.array(values) / 1e6

    names = ["Test"] + results["batch"].tolist()

    ax.plot(
        names,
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

    ax.set_ylabel(label)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=9)

fig.suptitle(
    "Динамика качества модели на новых батчах",
    fontsize=15
)

fig.tight_layout()

fig.savefig(
    FIG / "pr4_monitoring_metrics.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close(fig)

# строим график дрейфа признаков
plt.figure(figsize=(10, 6))

for feature in top_features:

    subset = drift[drift["feature"] == feature]

    plt.plot(
        subset["batch"],
        subset["PSI"],
        marker="o",
        linewidth=2,
        label=feature
    )

plt.axhline(
    0.10,
    color="orange",
    linestyle="--",
    label="Предупреждение"
)

plt.axhline(
    0.25,
    color="red",
    linestyle="--",
    label="Критический дрейф"
)

plt.xlabel("Батч")
plt.ylabel("PSI")
plt.title("Динамика дрейфа наиболее важных признаков")
plt.legend()
plt.grid(alpha=0.25)
plt.tight_layout()

plt.savefig(
    FIG / "pr4_monitoring_psi.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close()

# строим тепловую карту psi
matrix = drift.pivot(
    index="feature",
    columns="batch",
    values="PSI"
).reindex(top_features)

fig, ax = plt.subplots(figsize=(9, 5))

im = ax.imshow(
    matrix.to_numpy(),
    cmap="YlOrRd",
    aspect="auto",
    vmin=0,
    vmax=max(0.25, matrix.max().max())
)

ax.set_xticks(
    range(len(matrix.columns)),
    matrix.columns
)

ax.set_yticks(
    range(len(matrix.index)),
    matrix.index
)

for i in range(len(matrix.index)):
    for j in range(len(matrix.columns)):

        value = matrix.iloc[i, j]

        ax.text(
            j, i,
            f"{value:.3f}",
            ha="center",
            va="center"
        )

fig.colorbar(im, ax=ax, label="PSI")
ax.set_title("Тепловая карта дрейфа признаков")
fig.tight_layout()

fig.savefig(
    FIG / "pr4_monitoring_heatmap.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close(fig)

print("\n=== Результаты сохранены ===")
print("docs/pr4/monitoring_metrics.csv")
print("docs/pr4/monitoring_psi.csv")
print("figures/pr4_monitoring_metrics.png")
print("figures/pr4_monitoring_psi.png")
print("figures/pr4_monitoring_heatmap.png")
