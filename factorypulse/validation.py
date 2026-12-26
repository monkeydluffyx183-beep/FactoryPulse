"""Telemetry validation and physical-range checks.

The source forks used different sensor names and quality conventions.  This
module normalizes those differences while retaining explicit rejection reasons
for the dead-letter table.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from .domain import TelemetryReading

SENSOR_SPECS: dict[str, tuple[str, float, float]] = {
    "temperature": ("C", -40.0, 400.0),
    "vibration": ("mm/s", 0.0, 50.0),
    "pressure": ("bar", 0.0, 500.0),
    "rpm": ("rpm", 0.0, 50000.0),
    "current": ("A", 0.0, 500.0),
}

# Generic sensor_* names are used by C-MAPSS and the simulator.
GENERIC_SENSOR_LIMIT = 1_000_000.0


@dataclass(frozen=True)
class ValidationIssue:
    index: int
    reason: str
    reading: TelemetryReading | None = None

    def to_dict(self) -> dict:
        result = {"index": self.index, "reason": self.reason}
        if self.reading is not None:
            result["reading"] = self.reading.to_dict()
        return result


def sensor_spec(sensor: str) -> tuple[str, float, float]:
    normalized = sensor.strip().lower().replace("sensor_", "")
    if normalized in SENSOR_SPECS:
        return SENSOR_SPECS[normalized]
    if sensor.lower().startswith("sensor_"):
        return ("units", -GENERIC_SENSOR_LIMIT, GENERIC_SENSOR_LIMIT)
    return ("units", -GENERIC_SENSOR_LIMIT, GENERIC_SENSOR_LIMIT)


def validate_reading(reading: TelemetryReading) -> list[str]:
    errors: list[str] = []
    if not reading.machine_id:
        errors.append("machine_id must not be empty")
    if not reading.sensor:
        errors.append("sensor must not be empty")
    if not math.isfinite(reading.value):
        errors.append("value must be finite (NaN and infinity are rejected)")
    if not 0 <= reading.quality <= 100:
        errors.append("quality must be between 0 and 100")
    if math.isfinite(reading.value):
        unit, low, high = sensor_spec(reading.sensor)
        if not low <= reading.value <= high:
            errors.append(f"value {reading.value:g} outside [{low:g}, {high:g}] {unit}")
    return errors


def validate_batch(
    readings: Iterable[TelemetryReading | Mapping],
) -> tuple[list[TelemetryReading], list[ValidationIssue]]:
    valid: list[TelemetryReading] = []
    issues: list[ValidationIssue] = []
    for index, item in enumerate(readings):
        try:
            reading = item if isinstance(item, TelemetryReading) else TelemetryReading.from_dict(item)
        except (TypeError, ValueError, OverflowError) as exc:
            issues.append(ValidationIssue(index, f"invalid reading: {exc}"))
            continue
        errors = validate_reading(reading)
        if errors:
            issues.append(ValidationIssue(index, "; ".join(errors), reading))
        else:
            valid.append(reading)
    return valid, issues


def reading_key(reading: TelemetryReading) -> tuple[str, str, str]:
    return reading.machine_id, reading.sensor, reading.time.isoformat()
