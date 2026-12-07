from pathlib import Path
import sqlite3
import tempfile
from datetime import datetime

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "data" / "real_estate.db"

print("=== проверка требования n-03 ===")

# создаем временную копию базы
with tempfile.TemporaryDirectory() as tmp:

    test_db = Path(tmp) / "test_history.db"

    source = sqlite3.connect(DB)
    target = sqlite3.connect(test_db)

    source.backup(target)

    source.close()

    print("временная копия базы создана")

    # добавляем 12 тестовых порций
    for i in range(1, 13):

        batch = f"test_history_{i:02d}"

        values = {
            "RMSE_log": 0.40 + i * 0.001,
            "MAE_rub": 1800000 + i * 1000,
            "P15_pct": 45 + i * 0.1
        }

        for metric, value in values.items():

            target.execute(
                """
                INSERT INTO metrics_history
                (
                    batch,
                    metric,
                    value,
                    processed_at,
                    model_version
                )
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    batch,
                    metric,
                    value,
                    datetime.now().isoformat(),
                    "v3"
                )
            )

    target.commit()
    target.close()

    # повторно открываем базу
    conn = sqlite3.connect(test_db)

    batches = conn.execute(
        """
        SELECT COUNT(DISTINCT batch)
        FROM metrics_history
        WHERE batch LIKE 'test_history_%'
        """
    ).fetchone()[0]

    metrics = conn.execute(
        """
        SELECT COUNT(*)
        FROM metrics_history
        WHERE batch LIKE 'test_history_%'
        """
    ).fetchone()[0]

    integrity = conn.execute(
        "PRAGMA integrity_check"
    ).fetchone()[0]

    print("тестовых порций:", batches)
    print("сохраненных показателей:", metrics)
    print("проверка целостности:", integrity)

    passed = (
        batches == 12
        and metrics == 36
        and integrity == "ok"
    )

    print("результат n-03:", "PASS" if passed else "FAIL")

    conn.close()

    assert passed, "требование n-03 не выполнено"

print("временная база удалена")
print("основная база данных не изменена")
