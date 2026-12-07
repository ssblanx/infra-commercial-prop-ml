from pathlib import Path
from datetime import date
import sys
import json
import time

import joblib
import numpy as np
import pandas as pd

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, model_validator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from storage import get_connection
from features import clean


# создаем приложение
app = FastAPI(
    title="API оценки стоимости недвижимости",
    description=(
        "система анализа влияния инфраструктурных "
        "факторов на стоимость недвижимости"
    ),
    version="1.0.0"
)


# описываем структуру входных данных
class PropertyInput(BaseModel):

    full_sq: float = Field(ge=10, le=300)
    life_sq: float | None = Field(default=None, ge=0)
    kitch_sq: float | None = Field(default=None, ge=0)
    num_room: int | None = Field(default=None, ge=1, le=10)

    floor: int | None = Field(default=None, ge=1)
    max_floor: int | None = Field(default=None, ge=1)

    build_year: int | None = Field(
        default=None,
        ge=1860,
        le=date.today().year
    )

    timestamp: date = date(2015, 6, 30)

    material: int | None = Field(default=None, ge=1)
    state: int | None = Field(default=None, ge=1, le=4)

    sub_area: str = "missing"
    product_type: str = "OwnerOccupier"

    kremlin_km: float | None = Field(default=None, ge=0)
    sadovoe_km: float | None = Field(default=None, ge=0)
    ttk_km: float | None = Field(default=None, ge=0)
    bulvar_ring_km: float | None = Field(default=None, ge=0)

    cafe_count_1500: int | None = Field(default=None, ge=0)
    cafe_count_2000: int | None = Field(default=None, ge=0)
    cafe_count_3000: int | None = Field(default=None, ge=0)
    cafe_count_5000: int | None = Field(default=None, ge=0)

    metro_min_walk: float | None = Field(default=None, ge=0)
    kindergarten_km: float | None = Field(default=None, ge=0)
    school_km: float | None = Field(default=None, ge=0)
    park_km: float | None = Field(default=None, ge=0)
    green_zone_km: float | None = Field(default=None, ge=0)
    shopping_centers_km: float | None = Field(default=None, ge=0)
    public_transport_station_km: float | None = Field(default=None, ge=0)
    office_km: float | None = Field(default=None, ge=0)
    university_km: float | None = Field(default=None, ge=0)
    workplaces_km: float | None = Field(default=None, ge=0)
    catering_km: float | None = Field(default=None, ge=0)

    # проверяем логическую согласованность параметров
    @model_validator(mode="after")
    def validate_property(self):

        if (
            self.life_sq is not None
            and self.life_sq > self.full_sq
        ):
            raise ValueError(
                "жилая площадь больше общей"
            )

        if (
            self.kitch_sq is not None
            and self.kitch_sq > self.full_sq
        ):
            raise ValueError(
                "площадь кухни больше общей"
            )

        if (
            self.floor is not None
            and self.max_floor is not None
            and self.floor > self.max_floor
        ):
            raise ValueError(
                "этаж больше этажности здания"
            )

        if self.product_type not in (
            "Investment", "OwnerOccupier"
        ):
            raise ValueError(
                "некорректный тип объекта"
            )

        return self


# описываем структуру ответа
class PredictionResponse(BaseModel):

    predicted_price: float
    currency: str
    model_version: str
    processing_seconds: float


# загружаем активную модель
def load_model():

    config = json.loads(
        (ROOT / "models/current.json").read_text()
    )

    model = joblib.load(
        ROOT / "models" / config["model_file"]
    )

    return model, config["version"]


# проверяем состояние системы
@app.get("/health")
def health():

    try:

        model, version = load_model()

        conn = get_connection()

        try:
            conn.execute(
                "SELECT COUNT(*) FROM runs"
            ).fetchone()
        finally:
            conn.close()

        return {
            "status": "ok",
            "model_version": version,
            "model": "available",
            "database": "available"
        }

    except Exception as error:

        raise HTTPException(
            status_code=503,
            detail=str(error)
        )


# прогнозируем стоимость отдельного объекта
@app.post(
    "/predict",
    response_model=PredictionResponse
)
def predict(data: PropertyInput):

    start = time.perf_counter()

    try:

        model, version = load_model()

        # преобразуем запрос в таблицу признаков
        row = data.model_dump()
        row["id"] = -1
        row["timestamp"] = str(row["timestamp"])

        df = pd.DataFrame([row])

        # преобразуем отсутствующие значения
        for column in df.columns:

            if column not in (
                "timestamp",
                "sub_area",
                "product_type"
            ):

                df[column] = pd.to_numeric(
                    df[column],
                    errors="coerce"
                )

        # выполняем предварительную обработку
        df = clean(df)

        # получаем прогноз в логарифмической шкале
        prediction_log = model.predict(df)[0]

        # возвращаем прогноз в рублях
        prediction = float(
            np.expm1(prediction_log)
        )

        if not np.isfinite(prediction) or prediction <= 0:

            raise ValueError(
                "модель вернула некорректную стоимость"
            )

        elapsed = time.perf_counter() - start

        return {
            "predicted_price": round(prediction, 2),
            "currency": "RUB",
            "model_version": version,
            "processing_seconds": round(elapsed, 6)
        }

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )


# получаем показатели последнего обработанного батча
@app.get("/metrics")
def get_metrics():

    conn = get_connection()

    try:

        latest = conn.execute("""
            SELECT batch, model_version
            FROM runs
            WHERE status IN (
                'ACCEPTED',
                'ACCEPTED_WITH_WARNINGS'
            )
            ORDER BY run_id DESC
            LIMIT 1
        """).fetchone()

        if latest is None:

            return {
                "status": "no_data",
                "metrics": {}
            }

        rows = conn.execute("""
            SELECT metric, value
            FROM metrics_history
            WHERE batch = ?
            ORDER BY metric
        """, (latest["batch"],)).fetchall()

        return {
            "status": "ok",
            "batch": latest["batch"],
            "model_version": latest["model_version"],
            "metrics": {
                row["metric"]: row["value"]
                for row in rows
            }
        }

    finally:
        conn.close()
