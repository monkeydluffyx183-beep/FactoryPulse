import json

from factorypulse.simulator import FaultInjector, MemoryTransport, load_readings, replay


def test_fault_injector_and_replay(tmp_path):
    path = tmp_path / "readings.jsonl"
    row = {"time": "2026-01-01T00:00:00Z", "machine_id": "M1", "sensor": "rpm", "value": 100, "quality": 100}
    path.write_text(json.dumps(row) + "\n")
    readings = load_readings(path)
    transport = MemoryTransport()
    count = replay(readings, transport, rate_hz=1000, injector=FaultInjector(1.0), once=True)
    assert count == 1
    assert transport.payloads[0][0]["value"] > 100
    assert transport.payloads[0][0]["quality"] < 100
