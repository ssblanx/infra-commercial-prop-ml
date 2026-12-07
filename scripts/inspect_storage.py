import pandas as pd

from storage import get_connection


# подключаемся к базе данных
conn = get_connection()

try:

    # выводим историю запусков
    print("=== журнал запусков ===")

    runs = pd.read_sql_query("""
        SELECT
            run_id,
            batch,
            status,
            total_rows,
            accepted_rows,
            ROUND(duration_seconds, 4) AS seconds,
            model_version,
            message
        FROM runs
        ORDER BY run_id
    """, conn)

    print(runs.to_string(index=False))

    # выводим количество нарушений по правилам
    print("\n=== нарушения качества ===")

    violations = pd.read_sql_query("""
        SELECT
            batch,
            rule,
            description,
            action,
            COUNT(*) AS violations
        FROM quality_violations
        GROUP BY batch, rule, description, action
        ORDER BY batch, rule
    """, conn)

    print(violations.to_string(index=False))

    # выводим количество сохраненных объектов
    print("\n=== исходные данные ===")

    raw = pd.read_sql_query("""
        SELECT
            batch,
            quality_status,
            COUNT(*) AS objects
        FROM raw_data
        GROUP BY batch, quality_status
        ORDER BY batch, quality_status
    """, conn)

    if raw.empty:
        print("сохраненных объектов пока нет")
    else:
        print(raw.to_string(index=False))

    # выводим количество прогнозов
    print("\n=== прогнозы ===")

    predictions = pd.read_sql_query("""
        SELECT
            batch,
            model_version,
            COUNT(*) AS predictions
        FROM predictions
        GROUP BY batch, model_version
        ORDER BY batch
    """, conn)

    if predictions.empty:
        print("сохраненных прогнозов пока нет")
    else:
        print(predictions.to_string(index=False))

    # проверяем отсутствие повторяющихся объектов
    duplicates = conn.execute("""
        SELECT COUNT(*)
        FROM (
            SELECT object_id
            FROM raw_data
            GROUP BY object_id
            HAVING COUNT(*) > 1
        )
    """).fetchone()[0]

    print("\n=== проверка дубликатов ===")
    print("количество повторяющихся id:", duplicates)

    # проверяем целостность базы данных
    integrity = conn.execute(
        "PRAGMA integrity_check"
    ).fetchone()[0]

    print("целостность базы данных:", integrity)

finally:
    conn.close()
