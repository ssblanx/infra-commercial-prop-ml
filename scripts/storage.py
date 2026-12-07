from pathlib import Path
import sqlite3

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data/real_estate.db"


# создаем подключение к базе данных
def get_connection():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row

    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")

    return conn


# создаем структуру базы данных
def init_db():

    conn = get_connection()

    try:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS raw_data (
                batch TEXT NOT NULL,
                object_id INTEGER NOT NULL,
                timestamp TEXT NOT NULL,
                raw_json TEXT NOT NULL,
                price_doc REAL,
                quality_status TEXT NOT NULL,
                PRIMARY KEY (batch, object_id),
                UNIQUE (object_id)
            );

            CREATE TABLE IF NOT EXISTS predictions (
                batch TEXT NOT NULL,
                object_id INTEGER NOT NULL,
                predicted_price REAL NOT NULL,
                actual_price REAL,
                relative_error REAL,
                model_version TEXT NOT NULL,
                PRIMARY KEY (batch, object_id),
                FOREIGN KEY (batch, object_id)
                    REFERENCES raw_data (batch, object_id)
                    ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS metrics_history (
                batch TEXT NOT NULL,
                metric TEXT NOT NULL,
                value REAL,
                processed_at TEXT NOT NULL,
                model_version TEXT NOT NULL,
                PRIMARY KEY (batch, metric)
            );

            CREATE TABLE IF NOT EXISTS runs (
                run_id INTEGER PRIMARY KEY AUTOINCREMENT,
                batch TEXT NOT NULL,
                started_at TEXT NOT NULL,
                finished_at TEXT,
                status TEXT NOT NULL,
                total_rows INTEGER DEFAULT 0,
                accepted_rows INTEGER DEFAULT 0,
                duration_seconds REAL,
                model_version TEXT,
                message TEXT,
                source_hash TEXT
            );

            CREATE TABLE IF NOT EXISTS quality_violations (
                violation_id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id INTEGER NOT NULL,
                batch TEXT NOT NULL,
                row_index INTEGER,
                object_id INTEGER,
                rule TEXT NOT NULL,
                description TEXT NOT NULL,
                action TEXT NOT NULL,
                FOREIGN KEY (run_id)
                    REFERENCES runs (run_id)
            );

            CREATE INDEX IF NOT EXISTS idx_runs_batch
                ON runs (batch);

            CREATE INDEX IF NOT EXISTS idx_quality_batch
                ON quality_violations (batch);

            CREATE INDEX IF NOT EXISTS idx_metrics_name
                ON metrics_history (metric);
        """)

        conn.commit()

    finally:
        conn.close()


# проверяем созданные таблицы
def show_tables():

    conn = get_connection()

    try:
        tables = conn.execute("""
            SELECT name
            FROM sqlite_master
            WHERE type = 'table'
              AND name NOT LIKE 'sqlite_%'
            ORDER BY name
        """).fetchall()

        print("путь к базе данных:", DB_PATH)
        print("\nсозданные таблицы:")

        for table in tables:
            name = table["name"]

            count = conn.execute(
                f"SELECT COUNT(*) FROM {name}"
            ).fetchone()[0]

            print(f"{name}: {count} записей")

        result = conn.execute(
            "PRAGMA integrity_check"
        ).fetchone()[0]

        print("\nпроверка целостности:", result)

    finally:
        conn.close()


if __name__ == "__main__":
    init_db()
    show_tables()
