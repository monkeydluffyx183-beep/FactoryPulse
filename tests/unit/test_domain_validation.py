from datetime import datetime, timezone

import pytest

from factorypulse.domain import TelemetryReading
from factorypulse.validation import validate_batch, validate_reading


def test_reading_accepts_fork_field_aliases_and_normalizes_timezone():
    reading = TelemetryReading.from_dict(
        {"ts": "2026-01-01T00:00:00Z", "asset_id": "M1", "sensor_id": "temperature", "value": "22.5"}
    )
    assert reading.machine_id == "M1"
    assert reading.sensor == "temperature"
    assert reading.time.tzinfo == timezone.utc
    assert reading.value == 22.5


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_non_finite_values_are_rejected(value):
    reading = TelemetryReading(datetime(2026, 1, 1, tzinfo=timezone.utc), "M1", "temperature", value)
    assert any("finite" in error for error in validate_reading(reading))


def test_physical_range_and_quality_are_checked():
    reading = TelemetryReading(datetime(2026, 1, 1, tzinfo=timezone.utc), "M1", "vibration", 100, 101)
    errors = validate_reading(reading)
    assert any("outside" in error for error in errors)
    assert any("quality" in error for error in errors)


def test_batch_returns_indexed_dead_letter_issues():
    valid, issues = validate_batch(
        [
            {"time": "2026-01-01T00:00:00Z", "machine_id": "M1", "sensor": "rpm", "value": 1000},
            {"time": "2026-01-01T00:00:00Z", "machine_id": "M1", "sensor": "rpm", "value": -1},
        ]
    )
    assert len(valid) == 1
    assert issues[0].index == 1
