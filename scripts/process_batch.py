from pathlib import Path
from datetime import datetime
import argparse
import hashlib
import json
import time

import joblib
import numpy as np
import pandas as pd

from storage import get_connection, init_db
from features import clean, add_features
from data_quality_pr4 import validate_batch

from metrics import (
    calculate_metrics,
    median_price_per_sqm,
    calculate_baseline,
    calculate_improvement,
    calculate_degradation,
    calculate_psi,
    check_thresholds,
    monitoring_status
)

ROOT = Path(__file__).resolve().parents[1]


# получаем текущее время
def now():
    return datetime.now().isoformat(timespec="seconds")


# рассчитываем контрольную сумму файла
def file_hash(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


# загружаем активную модель
def load_active_model():

    config = json.loads(
        (ROOT / "models/current.json").read_text()
    )

    model = joblib.load(
        ROOT / "models" / config["model_file"]
    )

    return model, config["version"]


# загружаем исторические данные
def load_reference():

    train = pd.read_csv(
        ROOT / "data/train_pr3.csv"
    )

    test = pd.read_csv(
        ROOT / "data/test_holdout_pr3.csv"
    )

    known_ids = set(train["id"]) | set(test["id"])

    expected_columns = set(train.columns)

    train = clean(train)
    test = clean(test)

    train = train[train["price_doc"] > 0].copy()
    test = test[test["price_doc"] > 0].copy()

    return train, test, known_ids, expected_columns


# сохраняем показатели в базу данных
def save_metrics(conn, batch, result, version):

    rows = []

    for metric, value in result.items():

        value = float(value)

        if not np.isfinite(value):
            value = None

        rows.append((
            batch,
            metric,
            value,
            now(),
            version
        ))

    conn.executemany("""
        INSERT INTO metrics_history (
            batch, metric, value,
            processed_at, model_version
        )
        VALUES (?, ?, ?, ?, ?)
    """, rows)


# сохраняем нарушения качества
def save_violations(conn, run_id, details):

    rows = []

    for item in details:

        object_id = item["id"]

        if pd.isna(object_id):
            object_id = None
        else:
            object_id = int(object_id)

        rows.append((
            run_id,
            item["batch"],
            int(item["row_index"]),
            object_id,
            item["rule"],
            item["description"],
            item["action"]
        ))

    conn.executemany("""
        INSERT INTO quality_violations (
            run_id, batch, row_index,
            object_id, rule, description, action
        )
        VALUES (?, ?, ?, ?, ?, ?, ?)
    """, rows)


# выполняем обработку входного батча
def process_batch(path):

    start = time.perf_counter()

    path = Path(path).resolve()
    batch = path.stem

    init_db()

    conn = get_connection()
    run_id = None
    total_rows = 0

    try:

        model, version = load_active_model()
        source_hash = file_hash(path)

        # проверяем повторную загрузку файла
        previous = conn.execute("""
            SELECT source_hash, model_version
            FROM runs
            WHERE batch = ?
              AND status IN (
                  'ACCEPTED',
                  'ACCEPTED_WITH_WARNINGS'
              )
            ORDER BY run_id DESC
            LIMIT 1
        """, (batch,)).fetchone()

        cursor = conn.execute("""
            INSERT INTO runs (
                batch, started_at, status,
                model_version, source_hash
            )
            VALUES (?, ?, ?, ?, ?)
        """, (
            batch, now(), "RUNNING",
            version, source_hash
        ))

        run_id = cursor.lastrowid
        conn.commit()

        if (
            previous is not None
            and previous["source_hash"] == source_hash
            and previous["model_version"] == version
        ):

            elapsed = time.perf_counter() - start

            conn.execute("""
                UPDATE runs
                SET status = ?,
                    finished_at = ?,
                    duration_seconds = ?,
                    message = ?
                WHERE run_id = ?
            """, (
                "SKIPPED", now(), elapsed,
                "повторная загрузка без изменений",
                run_id
            ))

            conn.commit()

            print("батч уже обработан:", batch)
            print("статус: SKIPPED")
            print("дубликаты не созданы")

            return

        # загружаем исходные данные
        df = pd.read_csv(path)
        total_rows = len(df)

        if df.empty:
            raise ValueError("входной файл пуст")

        train, test, known_ids, expected_columns = (
            load_reference()
        )

        # проверяем соответствие схемы данных
        missing = expected_columns - set(df.columns)
        extra = set(df.columns) - expected_columns

        if missing or extra:
            raise ValueError(
                f"несоответствие схемы: "
                f"отсутствуют {sorted(missing)}, "
                f"лишние {sorted(extra)}"
            )

        # учитываем идентификаторы других батчей
        stored_ids = conn.execute("""
            SELECT object_id
            FROM raw_data
            WHERE batch != ?
        """, (batch,)).fetchall()

        known_ids.update(
            row["object_id"] for row in stored_ids
        )

        # проверяем качество данных
        accepted, summary, details, info = (
            validate_batch(df, known_ids, batch)
        )

        save_violations(conn, run_id, details)

        # прекращаем обработку отклоненного батча
        if (
            info["status"] == "REJECTED"
            or accepted.empty
        ):

            elapsed = time.perf_counter() - start

            conn.execute("""
                UPDATE runs
                SET status = ?,
                    finished_at = ?,
                    total_rows = ?,
                    accepted_rows = 0,
                    duration_seconds = ?,
                    message = ?
                WHERE run_id = ?
            """, (
                "REJECTED", now(), total_rows,
                elapsed,
                "батч не прошел проверку качества",
                run_id
            ))

            conn.commit()

            print("\nстатус обработки: REJECTED")
            print("прогнозы не сформированы")

            return

        # подготавливаем данные для модели
        prepared = clean(accepted)

        actual = prepared["price_doc"].to_numpy()
        pred_log = model.predict(prepared)
        predicted = np.expm1(pred_log)

        if not np.isfinite(predicted).all():
            raise ValueError("некорректные прогнозы")

        relative_error = (
            np.abs(actual - predicted) / actual
        )

        # рассчитываем показатели модели
        result = calculate_metrics(
            actual, pred_log
        )

        baseline_rmse = calculate_baseline(
            train, prepared
        )

        reference_rmse = calculate_metrics(
            test["price_doc"].to_numpy(),
            model.predict(test)
        )["RMSE_log"]

        result["baseline_RMSE"] = baseline_rmse

        result["improvement_pct"] = (
            calculate_improvement(
                result["RMSE_log"],
                baseline_rmse
            )
        )

        result["degradation_pct"] = (
            calculate_degradation(
                result["RMSE_log"],
                reference_rmse
            )
        )

        result["median_price_sqm"] = (
            median_price_per_sqm(prepared)
        )

        result["invalid_pct"] = info["invalid_pct"]

        result["coverage_pct"] = (
            len(prepared) / total_rows * 100
        )

        result["total_rows"] = total_rows
        result["accepted_rows"] = len(prepared)

        result["excluded_rows"] = info["excluded_rows"]

        result["manual_review_rows"] = (
            info["manual_review_rows"]
        )

        # сохраняем количество нарушений каждого правила
        for item in summary:

            result[
                "violations_" + item["rule"]
            ] = item["violations"]

        # рассчитываем дрейф важных признаков
        importance = pd.read_csv(
            ROOT / "docs/pr4/permutation_importance.csv"
        )

        top_features = (
            importance.head(5)["feature"].tolist()
        )

        reference = add_features(train.copy())
        current = add_features(prepared.copy())

        psi_values = []

        for feature in top_features:

            psi = calculate_psi(
                reference[feature],
                current[feature]
            )

            result["PSI_" + feature] = psi
            psi_values.append(psi)

        # проверяем критерии приемки
        checks = check_thresholds(result)

        status = monitoring_status(
            checks, psi_values
        )

        for name, passed in checks.items():
            result["check_" + name] = int(passed)

        result["monitoring_status_code"] = {
            "STABLE": 0,
            "WARNING": 1,
            "CRITICAL": 2
        }[status]

        # удаляем предыдущие результаты этого батча
        conn.execute(
            "DELETE FROM raw_data WHERE batch = ?",
            (batch,)
        )

        conn.execute(
            "DELETE FROM metrics_history WHERE batch = ?",
            (batch,)
        )

        # определяем статус каждой исходной записи
        accepted_ids = set(prepared["id"])

        violations_by_id = {}

        for item in details:

            object_id = item["id"]

            violations_by_id.setdefault(
                object_id, set()
            ).add(item["action"])

        raw_rows = []

        # сохраняем исходные записи без изменения значений
        for _, row in df.iterrows():

            object_id = int(row["id"])

            actions = violations_by_id.get(
                object_id, set()
            )

            if object_id in accepted_ids:

                quality_status = (
                    "corrected" if actions else "accepted"
                )

            elif "exclude" in actions:

                quality_status = "excluded"

            else:

                quality_status = "manual_review"

            price = row["price_doc"]

            raw_rows.append((
                batch,
                object_id,
                str(row["timestamp"]),
                row.to_json(force_ascii=False),
                None if pd.isna(price) else float(price),
                quality_status
            ))

        conn.executemany("""
            INSERT INTO raw_data (
                batch, object_id, timestamp,
                raw_json, price_doc, quality_status
            )
            VALUES (?, ?, ?, ?, ?, ?)
        """, raw_rows)

        # сохраняем прогнозы модели
        prediction_rows = []

        for object_id, pred, fact, error in zip(
            prepared["id"],
            predicted,
            actual,
            relative_error
        ):

            prediction_rows.append((
                batch,
                int(object_id),
                float(pred),
                float(fact),
                float(error),
                version
            ))

        conn.executemany("""
            INSERT INTO predictions (
                batch, object_id, predicted_price,
                actual_price, relative_error,
                model_version
            )
            VALUES (?, ?, ?, ?, ?, ?)
        """, prediction_rows)

        # сохраняем рассчитанные показатели
        save_metrics(
            conn, batch, result, version
        )

        elapsed = time.perf_counter() - start

        save_metrics(
            conn, batch,
            {"processing_seconds": elapsed},
            version
        )

        # завершаем запись в журнале запусков
        conn.execute("""
            UPDATE runs
            SET status = ?,
                finished_at = ?,
                total_rows = ?,
                accepted_rows = ?,
                duration_seconds = ?,
                message = ?
            WHERE run_id = ?
        """, (
            info["status"],
            now(),
            total_rows,
            len(prepared),
            elapsed,
            status,
            run_id
        ))

        conn.commit()

        # выводим результаты обработки
        print("\n=== результаты обработки ===")
        print("батч:", batch)
        print("версия модели:", version)

        for name, value in result.items():
            print(f"{name}: {value:.4f}")

        print("\n=== критерии приемки ===")

        for name, passed in checks.items():
            print(
                name,
                "PASS" if passed else "FAIL"
            )

        print("\nстатус загрузки:", info["status"])
        print("статус мониторинга:", status)
        print(f"время обработки: {elapsed:.3f} сек.")
        print("результаты сохранены в sqlite")

    except Exception as error:

        # отменяем незавершенные изменения
        conn.rollback()

        if run_id is not None:

            conn.execute("""
                UPDATE runs
                SET status = ?,
                    finished_at = ?,
                    total_rows = ?,
                    duration_seconds = ?,
                    message = ?
                WHERE run_id = ?
            """, (
                "ERROR",
                now(),
                total_rows,
                time.perf_counter() - start,
                str(error),
                run_id
            ))

            conn.commit()

        print("ошибка обработки:", error)

        raise

    finally:

        conn.close()


# получаем путь к файлу из командной строки
if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "path",
        help="путь к входному csv-файлу"
    )

    args = parser.parse_args()

    process_batch(args.path)
