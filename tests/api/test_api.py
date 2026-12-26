import pytest

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from factorypulse.api import create_app
from factorypulse.demo import seed_demo, train_demo_model
from factorypulse.storage import SQLiteStorage


@pytest.fixture()
def client():
    storage = SQLiteStorage(":memory:")
    seed_demo(storage, periods=6)
    model = train_demo_model(storage, "/tmp/factorypulse-api-test-model.json")
    app = create_app(storage=storage, model=model, demo=False)
    with TestClient(app) as test_client:
        yield test_client, storage
    storage.close()


def test_health_machines_and_detail(client):
    http, _ = client
    assert http.get("/health").status_code == 200
    machines = http.get("/api/v1/machines").json()
    assert len(machines) == 8
    detail = http.get("/api/v1/machines/BRG-04").json()
    assert detail["machine"]["machine_id"] == "BRG-04"
    assert detail["latest_readings"]


def test_predict_alert_ack_and_copilot_work_order(client):
    http, storage = client
    response = http.post("/api/v1/predict", json={"machine_id": "BRG-04"})
    assert response.status_code == 200
    assert response.json()["prediction"]["machine_id"] == "BRG-04"
    alerts = http.get("/api/v1/alerts").json()
    if alerts:
        acknowledged = http.post(f"/api/v1/alerts/{alerts[0]['id']}/acknowledge", json={"user": "test"})
        assert acknowledged.status_code == 200
    answer = http.post(
        "/api/v1/copilot",
        json={"message": "Draft a work order for BRG-04", "machine_id": "BRG-04", "create_work_order": True},
    )
    assert answer.status_code == 200
    assert answer.json()["work_order"]["id"] is not None
    assert len(storage.list_work_orders()) == 1


def test_ingestion_validation_and_drift(client):
    http, storage = client
    good = {"time": "2026-01-02T00:00:00Z", "machine_id": "CNC-07", "sensor": "temperature", "value": 100}
    bad = dict(good, value="NaN")
    # A JSON string is converted to NaN by the canonical reading parser and
    # rejected by the validator without relying on non-standard JSON NaN.
    response = http.post("/api/v1/telemetry", json={"readings": [good, bad]})
    assert response.status_code == 200
    assert response.json()["accepted"] == 1
    assert response.json()["rejected"] == 1
    assert storage.list_dead_letters()
    drift = http.post("/api/v1/drift/check", json={"reference": [1, 1, 1], "current": [10, 10, 10]})
    assert drift.status_code == 200
    assert drift.json()["is_drift"]


def test_metrics_and_shadow_comparison(client):
    http, _ = client
    metrics = http.get("/metrics")
    assert metrics.status_code == 200
    assert "factorypulse_machines" in metrics.text
    comparison = http.post(
        "/api/v1/shadow/compare",
        json={
            "machine_id": "M1",
            "production": {"anomaly_score": 0.2, "rul_hours": 100, "failure_prob": 0.1},
            "staging": {"anomaly_score": 0.25, "rul_hours": 100, "failure_prob": 0.1},
        },
    )
    assert comparison.status_code == 200
    assert comparison.json()["agreement"] is True
