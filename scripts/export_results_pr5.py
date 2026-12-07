from pathlib import Path
import sqlite3
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs/pr5"

DOCS.mkdir(parents=True, exist_ok=True)

conn = sqlite3.connect(
    ROOT / "data/real_estate.db"
)

print("=== экспорт итоговых результатов ===")

# сохраняем историю показателей
metrics = pd.read_sql_query(
    """
    SELECT *
    FROM metrics_history
    ORDER BY batch, metric
    """,
    conn
)

metrics.to_csv(
    DOCS / "final_metrics_history.csv",
    index=False
)

# формируем сводную таблицу показателей
summary = metrics.pivot(
    index=["batch", "model_version"],
    columns="metric",
    values="value"
).reset_index()

summary.to_csv(
    DOCS / "final_metrics_summary.csv",
    index=False
)

# сохраняем журнал запусков
runs = pd.read_sql_query(
    "SELECT * FROM runs ORDER BY run_id",
    conn
)

runs.to_csv(
    DOCS / "final_runs.csv",
    index=False
)

# сохраняем прогнозы
predictions = pd.read_sql_query(
    """
    SELECT *
    FROM predictions
    ORDER BY batch, object_id
    """,
    conn
)

predictions.to_csv(
    DOCS / "final_predictions.csv",
    index=False
)

# сохраняем нарушения качества
violations = pd.read_sql_query(
    """
    SELECT *
    FROM quality_violations
    ORDER BY run_id, violation_id
    """,
    conn
)

violations.to_csv(
    DOCS / "final_quality_violations.csv",
    index=False
)

# сохраняем распределение статусов объектов
quality = pd.read_sql_query(
    """
    SELECT
        batch,
        quality_status,
        COUNT(*) AS object_count
    FROM raw_data
    GROUP BY batch, quality_status
    ORDER BY batch, quality_status
    """,
    conn
)

quality.to_csv(
    DOCS / "final_quality_summary.csv",
    index=False
)

print("записей истории метрик:", len(metrics))
print("обработанных порций:", len(summary))
print("записей журнала запусков:", len(runs))
print("сохраненных прогнозов:", len(predictions))
print("записей о нарушениях:", len(violations))

print("\n=== итоговые показатели по порциям ===")

columns = [
    "batch",
    "model_version",
    "RMSE_log",
    "MAE_rub",
    "P15_pct",
    "improvement_pct",
    "degradation_pct",
    "invalid_pct",
    "coverage_pct",
    "processing_seconds"
]

print(
    summary[columns].round(4).to_string(index=False)
)

print("\n=== распределение статусов объектов ===")

print(quality.to_string(index=False))

print("\nпроверка целостности базы:")

print(
    conn.execute(
        "PRAGMA integrity_check"
    ).fetchone()[0]
)

conn.close()

print("\nвсе результаты успешно сохранены")
print("основная база данных не изменена")
