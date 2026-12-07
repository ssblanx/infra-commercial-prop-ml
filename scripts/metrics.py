import numpy as np
import pandas as pd


# задаем пороги приемки модели
THRESHOLDS = {
    "RMSE_log": 0.50,
    "MAE_rub": 2_000_000,
    "P15_pct": 40,
    "improvement_pct": 10,
    "degradation_pct": 10,
    "psi_warning": 0.10,
    "psi_critical": 0.25,
    "batch_seconds": 120,
    "api_seconds": 2
}


# рассчитываем метрики качества модели
def calculate_metrics(actual, pred_log):

    actual = np.asarray(actual, dtype=float)
    pred_log = np.asarray(pred_log, dtype=float)

    if actual.size == 0:
        raise ValueError("нет данных для расчета метрик")

    if actual.shape != pred_log.shape:
        raise ValueError("размеры массивов не совпадают")

    if not np.isfinite(actual).all() or (actual <= 0).any():
        raise ValueError("некорректные фактические цены")

    if not np.isfinite(pred_log).all():
        raise ValueError("некорректные прогнозы")

    predicted = np.expm1(pred_log)

    residual = actual - predicted
    relative_error = np.abs(residual) / actual

    p15 = np.mean(relative_error <= 0.15) * 100

    return {
        "RMSE_log": float(
            np.sqrt(
                np.mean(
                    (np.log1p(actual) - pred_log) ** 2
                )
            )
        ),
        "MAE_rub": float(
            np.mean(np.abs(residual))
        ),
        "P15_pct": float(p15),
        "Mean_residual_rub": float(
            np.mean(residual)
        ),
        "error_over_15_pct": float(100 - p15)
    }


# рассчитываем медианную стоимость квадратного метра
def median_price_per_sqm(df):

    valid = df.loc[
        (df["full_sq"] > 0)
        & (df["price_doc"] > 0)
    ]

    if valid.empty:
        return np.nan

    return float(
        (valid["price_doc"] / valid["full_sq"]).median()
    )


# рассчитываем показатели базовых моделей
def calculate_baseline(train, current):

    median_price = np.median(
        np.log1p(train["price_doc"])
    )

    median_sqm = np.nanmedian(
        train["price_doc"] / train["full_sq"]
    )

    median_area = train["full_sq"].median()

    area = current["full_sq"].fillna(
        median_area
    ).to_numpy()

    actual = current["price_doc"].to_numpy()

    pred_rule = np.log1p(
        np.clip(area * median_sqm, 1, None)
    )

    pred_median = np.full(
        len(current), median_price
    )

    rmse_rule = calculate_metrics(
        actual, pred_rule
    )["RMSE_log"]

    rmse_median = calculate_metrics(
        actual, pred_median
    )["RMSE_log"]

    return float(min(rmse_rule, rmse_median))


# рассчитываем улучшение относительно baseline
def calculate_improvement(rmse, baseline_rmse):

    if baseline_rmse <= 0:
        return np.nan

    return float(
        (1 - rmse / baseline_rmse) * 100
    )


# рассчитываем деградацию относительно тестовой выборки
def calculate_degradation(rmse, reference_rmse):

    if reference_rmse <= 0:
        return np.nan

    return float(
        (rmse / reference_rmse - 1) * 100
    )


# рассчитываем psi с учетом пропущенных значений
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

    # добавляем сглаживание пустых интервалов
    ref_counts = np.array(
        ref_counts, dtype=float
    ) + 0.5

    current_counts = np.array(
        current_counts, dtype=float
    ) + 0.5

    p = ref_counts / ref_counts.sum()
    q = current_counts / current_counts.sum()

    return float(
        np.sum((q - p) * np.log(q / p))
    )


# определяем статус дрейфа признаков
def drift_status(psi):

    if not np.isfinite(psi):
        return "UNAVAILABLE"

    if psi < THRESHOLDS["psi_warning"]:
        return "STABLE"

    if psi < THRESHOLDS["psi_critical"]:
        return "WARNING"

    return "CRITICAL"


# проверяем критерии приемки модели
def check_thresholds(result):

    return {
        "RMSE": bool(
            result["RMSE_log"] <= THRESHOLDS["RMSE_log"]
        ),
        "MAE": bool(
            result["MAE_rub"] <= THRESHOLDS["MAE_rub"]
        ),
        "P15": bool(
            result["P15_pct"] >= THRESHOLDS["P15_pct"]
        ),
        "Baseline": bool(
            result["improvement_pct"]
            >= THRESHOLDS["improvement_pct"]
        ),
        "Degradation": bool(
            result["degradation_pct"]
            <= THRESHOLDS["degradation_pct"]
        )
    }


# определяем общий статус мониторинга
def monitoring_status(checks, psi_values):

    statuses = [
        drift_status(value)
        for value in psi_values
    ]

    if not all(checks.values()) or "CRITICAL" in statuses:
        return "CRITICAL"

    if "WARNING" in statuses or "UNAVAILABLE" in statuses:
        return "WARNING"

    return "STABLE"


# проверяем работоспособность модуля
if __name__ == "__main__":

    actual = np.array([
        5_000_000,
        7_000_000,
        10_000_000
    ])

    predicted = np.array([
        4_800_000,
        6_000_000,
        8_000_000
    ])

    result = calculate_metrics(
        actual,
        np.log1p(predicted)
    )

    print("=== проверка расчета метрик ===")

    for name, value in result.items():
        print(f"{name}: {value:.4f}")

    assert np.isclose(result["MAE_rub"], 1_066_666.6667)
    assert np.isclose(result["P15_pct"], 66.6667)
    assert np.isclose(result["error_over_15_pct"], 33.3333)

    # проверяем psi на одинаковых распределениях
    reference = pd.Series([1, 2, 3, 4, 5])

    psi = calculate_psi(reference, reference)

    print(f"\npsi одинаковых распределений: {psi:.4f}")
    print("статус дрейфа:", drift_status(psi))

    assert np.isclose(psi, 0)

    print("\nвсе проверки успешно пройдены")
