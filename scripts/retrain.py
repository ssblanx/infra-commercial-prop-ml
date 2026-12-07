import json
import hashlib
import time
from pathlib import Path
from datetime import datetime

import joblib
import numpy as np
import pandas as pd

from sklearn.base import clone

from storage import get_connection
from features import clean
from metrics import (
    THRESHOLDS,
    calculate_metrics,
    calculate_baseline,
    calculate_improvement,
    calculate_degradation,
    check_thresholds
)


ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
DOCS = ROOT / "docs" / "pr5"

DOCS.mkdir(parents=True, exist_ok=True)


# проверяем необходимость переобучения
def check_retraining(active_version):

    conn = get_connection()

    try:
        history = pd.read_sql_query("""
            SELECT batch, metric, value, model_version
            FROM metrics_history
            ORDER BY batch
        """, conn)
    finally:
        conn.close()

    if history.empty:
        return False, []

    versions = (
        history[["batch", "model_version"]]
        .drop_duplicates(subset="batch")
        .set_index("batch")["model_version"]
    )

    history = history.pivot(
        index="batch",
        columns="metric",
        values="value"
    ).sort_index()

    if versions.loc[history.index[-1]] != active_version:
        return False, []

    checks = [
        "check_RMSE",
        "check_MAE",
        "check_P15",
        "check_Baseline",
        "check_Degradation"
    ]

    psi_columns = [
        col for col in history.columns
        if col.startswith("PSI_")
    ]

    latest = history.iloc[-1]

    critical_drift = any(
        latest[col] >= THRESHOLDS["psi_critical"]
        for col in psi_columns
    )

    consecutive_failures = False

    if len(history) >= 2:

        last_two = history.iloc[-2:]

        same_version = all(
            versions.loc[batch] == active_version
            for batch in last_two.index
        )

        consecutive_failures = bool(
            same_version
            and (last_two[checks] == 0)
            .any(axis=1)
            .all()
        )

    reasons = []

    if consecutive_failures:
        reasons.append(
            "нарушение критериев на двух последовательных батчах"
        )

    if critical_drift:
        reasons.append(
            "обнаружен критический дрейф признаков"
        )

    return bool(reasons), reasons


# загружаем допущенные объекты из базы данных
def load_batch(batch):

    conn = get_connection()

    try:
        rows = conn.execute("""
            SELECT raw_json
            FROM raw_data
            WHERE batch = ?
              AND quality_status IN (
                  'accepted', 'corrected'
              )
            ORDER BY timestamp, object_id
        """, (batch,)).fetchall()

    finally:
        conn.close()

    if not rows:
        raise ValueError(
            f"нет допущенных объектов: {batch}"
        )

    df = pd.DataFrame([
        json.loads(row["raw_json"])
        for row in rows
    ])

    # повторяем исправления по правилам q04 и q05
    invalid_year = (
        df["build_year"].notna()
        & ~df["build_year"].between(
            1860, datetime.now().year
        )
    )

    df.loc[invalid_year, "build_year"] = np.nan

    invalid_state = (
        df["state"].notna()
        & ~df["state"].isin([1, 2, 3, 4])
    )

    df.loc[invalid_state, "state"] = np.nan

    return prepare(df)


# выполняем очистку и сортировку данных
def prepare(df):

    df = clean(df)

    df = df.loc[
        df["price_doc"].notna()
        & (df["price_doc"] > 0)
    ].copy()

    df["timestamp"] = pd.to_datetime(
        df["timestamp"]
    )

    return df.sort_values(
        ["timestamp", "id"]
    ).reset_index(drop=True)


# формируем контрольную и обучающую выборки
def build_datasets():

    original = prepare(
        pd.read_csv(ROOT / "data" / "train_pr3.csv")
    )

    holdout = prepare(
        pd.read_csv(ROOT / "data" / "test_holdout_pr3.csv")
    )

    conn = get_connection()

    try:
        batches = [
            row["batch"]
            for row in conn.execute("""
                SELECT DISTINCT batch
                FROM predictions
                ORDER BY batch
            """).fetchall()
        ]
    finally:
        conn.close()

    if not batches:
        raise ValueError("нет обработанных батчей")

    latest_batch = batches[-1]

    latest = load_batch(latest_batch)

    split = int(len(latest) * 0.70)

    if split == 0 or split == len(latest):
        raise ValueError("недостаточно данных")

    latest_train = latest.iloc[:split].copy()
    control = latest.iloc[split:].copy()

    parts = [original]

    sources = ["train_pr3.csv"]

    print("\\n=== формирование выборок ===")
    print("исходная обучающая выборка:", len(original))

    for batch in batches[:-1]:

        df = load_batch(batch)

        parts.append(df)
        sources.append(batch)

        print(f"объекты {batch}:", len(df))

    parts.append(latest_train)

    sources.append(
        f"{latest_batch}_first_70_percent"
    )

    train = prepare(
        pd.concat(parts, ignore_index=True)
    )

    control_source = (
        f"{latest_batch}_last_30_percent"
    )

    # проверяем отсутствие пересечений
    train_ids = set(train["id"])
    control_ids = set(control["id"])
    holdout_ids = set(holdout["id"])

    assert not train_ids.intersection(control_ids)
    assert not train_ids.intersection(holdout_ids)
    assert not control_ids.intersection(holdout_ids)

    assert train["timestamp"].max() <= (
        control["timestamp"].min()
    )

    print(
        f"обучающая часть {latest_batch}:",
        len(latest_train)
    )

    print("итоговая обучающая выборка:", len(train))
    print("новая контрольная выборка:", len(control))
    print("исходная тестовая выборка:", len(holdout))

    print(
        "период обучения:",
        train["timestamp"].min().date(),
        "—",
        train["timestamp"].max().date()
    )

    print(
        "контрольный период:",
        control["timestamp"].min().date(),
        "—",
        control["timestamp"].max().date()
    )

    print("пересечения выборок отсутствуют")

    return (
        original,
        train,
        control,
        holdout,
        sources,
        control_source
    )


# оцениваем модель на контрольной выборке
def evaluate(model, control, holdout, baseline):

    actual = control["price_doc"].to_numpy()

    predicted_log = model.predict(control)

    result = calculate_metrics(
        actual,
        predicted_log
    )

    reference = calculate_metrics(
        holdout["price_doc"].to_numpy(),
        model.predict(holdout)
    )

    result["reference_RMSE"] = reference["RMSE_log"]

    result["baseline_RMSE"] = baseline

    result["improvement_pct"] = (
        calculate_improvement(
            result["RMSE_log"],
            baseline
        )
    )

    result["degradation_pct"] = (
        calculate_degradation(
            result["RMSE_log"],
            reference["RMSE_log"]
        )
    )

    return result


# рассчитываем контрольную сумму файла
def file_hash(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


# сохраняем идентификаторы выборок
def save_dataset_ids(train, control, holdout, version):

    parts = []

    for name, df in [
        ("train", train),
        ("control", control),
        ("holdout", holdout)
    ]:

        part = df[["id", "timestamp"]].copy()
        part["dataset"] = name
        parts.append(part)

    path = DOCS / f"retraining_dataset_ids_{version}.csv"

    pd.concat(
        parts,
        ignore_index=True
    ).to_csv(path, index=False)

    return path


# основной сценарий переобучения
def main():

    start = time.perf_counter()

    print("=== проверка необходимости переобучения ===")

    current = json.loads(
        (MODELS / "current.json").read_text(
            encoding="utf-8"
        )
    )

    active_version = current["version"]

    required, reasons = check_retraining(
        active_version
    )

    print(
        "переобучение необходимо:",
        "да" if required else "нет"
    )

    for reason in reasons:
        print("причина:", reason)

    if not required:
        return

    # загружаем действующую модель
    current = json.loads(
        (MODELS / "current.json").read_text(
            encoding="utf-8"
        )
    )

    active_version = current["version"]

    versions = []

    for file in MODELS.glob("model_v*.*"):

        suffix = file.stem.removeprefix("model_v")

        if suffix.isdigit():
            versions.append(int(suffix))

    candidate_version = f"v{max(versions) + 1}"

    candidate_path = (
        MODELS / f"model_{candidate_version}.joblib"
    )

    metadata_path = (
        MODELS / f"model_{candidate_version}.json"
    )

    if candidate_path.exists() or metadata_path.exists():
        raise FileExistsError(
            "перезапись версии запрещена"
        )

    print("действующая модель:", active_version)
    print("новая версия:", candidate_version)

    active_model = joblib.load(
        MODELS / current["model_file"]
    )

    (
        original,
        train,
        control,
        holdout,
        sources,
        control_source
    ) = build_datasets()

    # создаем новый необученный пайплайн
    candidate = clone(active_model)

    print("\n=== параметры модели ===")

    params = candidate.named_steps[
        "model"
    ].get_params()

    for name, value in params.items():
        print(f"{name}: {value}")

    # обучаем модель на расширенной выборке
    print(f"\n=== обучение модели {candidate_version} ===")

    training_start = time.perf_counter()

    candidate.fit(
        train,
        np.log1p(train["price_doc"])
    )

    training_seconds = (
        time.perf_counter() - training_start
    )

    print("обучение завершено")

    print(
        f"время обучения: {training_seconds:.4f} с"
    )

    # используем одинаковый baseline для обеих моделей
    baseline = calculate_baseline(
        original,
        control
    )

    old_result = evaluate(
        active_model,
        control,
        holdout,
        baseline
    )

    new_result = evaluate(
        candidate,
        control,
        holdout,
        baseline
    )

    comparison = pd.DataFrame(
        [old_result, new_result],
        index=[active_version, candidate_version]
    )

    comparison.index.name = "model_version"

    print("\n=== сравнение моделей ===")

    print(
        comparison.T.round(4).to_string()
    )

    comparison.to_csv(
        DOCS / f"retraining_comparison_{candidate_version}.csv"
    )

    # проверяем критерии приемки
    old_checks = check_thresholds(old_result)
    new_checks = check_thresholds(new_result)

    acceptance = pd.DataFrame({
        active_version: old_checks,
        candidate_version: new_checks
    })

    print("\n=== критерии приемки ===")

    print(
        acceptance.replace({
            True: "PASS",
            False: "FAIL"
        }).to_string()
    )

    acceptance.to_csv(
        DOCS / f"retraining_acceptance_{candidate_version}.csv"
    )

    # проверяем преимущество новой модели
    relative_checks = {
        "rmse_improved": bool(
            new_result["RMSE_log"]
            < old_result["RMSE_log"]
        ),
        "mae_not_worse": bool(
            new_result["MAE_rub"]
            <= old_result["MAE_rub"]
        ),
        "p15_not_worse": bool(
            new_result["P15_pct"]
            >= old_result["P15_pct"]
        )
    }

    approved = (
        all(new_checks.values())
        and all(relative_checks.values())
    )

    print("\n=== сравнение с действующей моделью ===")

    for name, passed in relative_checks.items():
        print(
            name,
            "PASS" if passed else "FAIL"
        )

    # сохраняем модель независимо от решения
    joblib.dump(candidate, candidate_path)

    dataset_path = save_dataset_ids(
        train,
        control,
        holdout,
        candidate_version
    )

    metadata = {
        "version": candidate_version,
        "parent_version": active_version,
        "model_type": type(
            candidate.named_steps["model"]
        ).__name__,
        "created_at": datetime.now().isoformat(),
        "parameters": params,
        "training_rows": len(train),
        "control_rows": len(control),
        "holdout_rows": len(holdout),
        "training_seconds": training_seconds,
        "training_sources": sources,
        "control_source": control_source,
        "training_start": str(
            train["timestamp"].min()
        ),
        "training_end": str(
            train["timestamp"].max()
        ),
        "control_start": str(
            control["timestamp"].min()
        ),
        "control_end": str(
            control["timestamp"].max()
        ),
        "retraining_reasons": reasons,
        "metrics": new_result,
        "acceptance_checks": new_checks,
        "relative_checks": relative_checks,
        "approved": approved,
        "decision": (
            "APPROVED" if approved else "REJECTED"
        ),
        "model_sha256": file_hash(candidate_path),
        "dataset_ids_sha256": file_hash(dataset_path)
    }

    metadata_path.write_text(
        json.dumps(
            metadata,
            ensure_ascii=False,
            indent=4,
            default=str
        ),
        encoding="utf-8"
    )

    print("\n=== итоговое решение ===")

    if approved:
        print(f"модель {candidate_version} прошла критерии приемки")
        print("модель рекомендована к активации")
    else:
        print(f"модель {candidate_version} не прошла критерии приемки")
        print("замена действующей модели не рекомендуется")

    print("активная модель не изменена:", active_version)

    print("кандидат сохранен:", candidate_path.name)
    print("метаданные сохранены:", metadata_path.name)

    print(
        f"общее время: "
        f"{time.perf_counter() - start:.4f} с"
    )


if __name__ == "__main__":
    main()
