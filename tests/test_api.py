from pathlib import Path
import sys
import time
import math

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.api import app


# создаем тестовый клиент
client = TestClient(app)


# задаем характеристики тестового объекта
VALID_PROPERTY = {
    "full_sq": 65,
    "life_sq": 40,
    "kitch_sq": 10,
    "num_room": 2,
    "floor": 5,
    "max_floor": 12,
    "build_year": 2005,
    "timestamp": "2015-06-30",
    "material": 1,
    "state": 2,
    "sub_area": "Nekrasovka",
    "product_type": "OwnerOccupier",
    "kremlin_km": 18,
    "sadovoe_km": 16,
    "ttk_km": 13,
    "bulvar_ring_km": 17,
    "cafe_count_1500": 10,
    "cafe_count_2000": 20,
    "cafe_count_3000": 35,
    "cafe_count_5000": 70,
    "metro_min_walk": 10,
    "kindergarten_km": 0.4,
    "school_km": 0.6,
    "park_km": 1.2,
    "green_zone_km": 0.8,
    "shopping_centers_km": 1.5,
    "public_transport_station_km": 0.3,
    "office_km": 2,
    "university_km": 4,
    "workplaces_km": 2.5,
    "catering_km": 0.5
}


# тест 1: проверяем доступность системы
def test_health():

    response = client.get("/health")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "ok"
    assert data["model"] == "available"
    assert data["database"] == "available"
    assert data["model_version"]


# тест 2: проверяем корректный прогноз
def test_predict_valid():

    response = client.post(
        "/predict",
        json=VALID_PROPERTY
    )

    assert response.status_code == 200

    data = response.json()

    assert math.isfinite(data["predicted_price"])
    assert data["predicted_price"] > 0
    assert data["currency"] == "RUB"
    assert data["model_version"]
    assert data["processing_seconds"] >= 0


# тест 3: проверяем отрицательную площадь
def test_invalid_area():

    data = VALID_PROPERTY.copy()
    data["full_sq"] = -50

    response = client.post(
        "/predict",
        json=data
    )

    assert response.status_code == 422


# тест 4: проверяем соотношение площадей
def test_invalid_life_sq():

    data = VALID_PROPERTY.copy()
    data["life_sq"] = 80

    response = client.post(
        "/predict",
        json=data
    )

    assert response.status_code == 422
    assert "жилая площадь больше общей" in str(
        response.json()
    )


# тест 5: проверяем этажность здания
def test_invalid_floor():

    data = VALID_PROPERTY.copy()
    data["floor"] = 15
    data["max_floor"] = 12

    response = client.post(
        "/predict",
        json=data
    )

    assert response.status_code == 422
    assert "этаж больше этажности здания" in str(
        response.json()
    )


# тест 6: проверяем получение метрик
def test_metrics():

    response = client.get("/metrics")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "ok"
    assert data["batch"]
    assert data["model_version"]

    metrics = data["metrics"]

    assert len(metrics) == 34
    assert "RMSE_log" in metrics
    assert "MAE_rub" in metrics
    assert "P15_pct" in metrics
    assert "invalid_pct" in metrics
    assert "monitoring_status_code" in metrics

    assert metrics["RMSE_log"] >= 0
    assert metrics["MAE_rub"] >= 0
    assert 0 <= metrics["P15_pct"] <= 100


# тест 7: проверяем скорость прогнозирования
def test_prediction_speed():

    start = time.perf_counter()

    response = client.post(
        "/predict",
        json=VALID_PROPERTY
    )

    elapsed = time.perf_counter() - start

    assert response.status_code == 200
    assert elapsed <= 2.0

    print(
        f"\nвремя выполнения тестового запроса: "
        f"{elapsed:.6f} с"
    )
