from factorypulse.alerts import HysteresisAlertEngine, health_score
from factorypulse.copilot import Copilot, LocalRetriever
from factorypulse.demo import seed_demo
from factorypulse.domain import Prediction, utc_now
from factorypulse.drift import detect_drift, ks_statistic
from factorypulse.storage import SQLiteStorage


def prediction(score):
    return Prediction(utc_now(), "M1", anomaly_score=score)


def test_hysteresis_opens_and_closes_only_after_recovery():
    engine = HysteresisAlertEngine()
    assert any(d.action == "opened" for d in engine.evaluate(prediction(0.9)))
    assert not any(d.action == "closed" for d in engine.evaluate(prediction(0.5)))
    assert any(d.action == "closed" for d in engine.evaluate(prediction(0.2)))


def test_health_score_is_bounded():
    assert health_score(1, 0, 1, 3) == 0
    assert health_score(0, 1000, 0, 0) == 100


def test_alert_recovery_is_restored_from_storage_and_ack_is_deduplicated():
    from factorypulse.alerts import process_prediction
    from factorypulse.domain import Machine

    storage = SQLiteStorage(":memory:")
    storage.upsert_machine(Machine("M1"))
    high = Prediction(utc_now(), "M1", anomaly_score=0.95)
    process_prediction(storage, high, HysteresisAlertEngine())
    alert = storage.list_active_alerts("M1")[0]
    storage.acknowledge_alert(alert.id, "operator")
    # A new engine represents a service restart; the acknowledged alert must
    # still suppress a duplicate and then close when the signal recovers.
    process_prediction(storage, high, HysteresisAlertEngine())
    assert len(storage.list_active_alerts("M1")) == 1
    process_prediction(storage, prediction(0.1), HysteresisAlertEngine())
    assert not storage.list_active_alerts("M1")


def test_drift_metrics_detect_shift():
    result = detect_drift([1, 1.1, 0.9, 1.0], [1, 1.1, 0.9, 1.0])
    assert result["psi"] < 0.01
    shifted = detect_drift([1, 1.1, 0.9, 1.0], [10, 11, 9, 10])
    assert shifted["is_drift"]
    assert ks_statistic([1, 2], [3, 4]) == 1


def test_copilot_returns_citations_and_persists_work_order():
    storage = SQLiteStorage(":memory:")
    seed_demo(storage, periods=4)
    copilot = Copilot(storage)
    retrieved = LocalRetriever().retrieve("bearing vibration inspection")
    assert retrieved and retrieved[0].document.id == "vibration-bearing"
    answer = copilot.answer("Why is BRG-04 vibrating?", "BRG-04")
    assert answer["citations"]
    order = copilot.answer("Draft a work order for BRG-04", "BRG-04", True)
    assert order["work_order"]["id"] is not None
    assert len(storage.list_work_orders()) == 1
