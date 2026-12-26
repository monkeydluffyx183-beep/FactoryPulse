from factorypulse.alerts import process_prediction
from factorypulse.copilot import Copilot
from factorypulse.demo import seed_demo, train_demo_model
from factorypulse.drift import detect_drift
from factorypulse.storage import SQLiteStorage


def test_end_to_end_demo_pipeline():
    storage = SQLiteStorage(":memory:")
    seed_demo(storage, periods=8)
    model = train_demo_model(storage, "/tmp/factorypulse-integration-model.json")
    for machine in storage.list_machines():
        readings = storage.latest_readings(machine.machine_id)
        prediction = model.predict(machine.machine_id, readings)
        process_prediction(storage, prediction)
    assert storage.stats()["predictions"] == 8
    answer = Copilot(storage).answer("What is the status of BRG-04?", "BRG-04")
    assert answer["evidence"]["machine"]["machine_id"] == "BRG-04"
    assert detect_drift([1, 2], [1, 2])["is_drift"] is False
