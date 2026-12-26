from factorypulse.alerts import HysteresisAlertEngine, process_prediction
from factorypulse.demo import seed_demo
from factorypulse.domain import Alert, Prediction, WorkOrder
from factorypulse.storage import SQLiteStorage


def test_seed_is_idempotent_and_deduplicates_telemetry():
    storage = SQLiteStorage(":memory:")
    first = seed_demo(storage, periods=4)
    second = seed_demo(storage, periods=4)
    assert first["telemetry"] == second["telemetry"] == 8 * 4 * 5
    assert len(storage.list_machines()) == 8
    assert len(storage.list_sensors()) == 40
    assert storage.stats()["telemetry"] == 160


def test_alert_and_work_order_repository_round_trip():
    storage = SQLiteStorage(":memory:")
    alert = Alert("M1", message="test alert")
    alert_id, created = storage.create_alert(alert)
    assert created and alert_id > 0
    duplicate_id, created = storage.create_alert(alert)
    assert not created and duplicate_id == alert_id
    storage.acknowledge_alert(alert_id, "tech")
    assert storage.get_alert(alert_id).acknowledged
    order = WorkOrder("M1", "Inspect", "Evidence", "Inspect bearing")
    order.id = storage.create_work_order(order)
    assert storage.list_work_orders()[0].title == "Inspect"


def test_prediction_processing_persists_prediction_and_alert():
    storage = SQLiteStorage(":memory:")
    storage.upsert_machine(__import__("factorypulse.domain", fromlist=["Machine"]).Machine("M1"))
    prediction = Prediction(
        __import__("factorypulse.domain", fromlist=["utc_now"]).utc_now(), "M1", anomaly_score=0.95
    )
    result = process_prediction(storage, prediction, HysteresisAlertEngine())
    assert result["prediction_id"] == 1
    assert storage.list_predictions("M1")
    assert storage.list_alerts("M1", status="open")
