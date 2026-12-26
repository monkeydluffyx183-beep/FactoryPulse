"""Deterministic feature engineering for long-form telemetry.

The functions accept either :class:`TelemetryReading` objects or dictionaries,
which makes them useful for MQTT payloads, CSV datasets, and tests.  They use
only the Python standard library so feature computation is identical in the
small demo and in containerized services.
"""

from __future__ import annotations

import cmath
import csv
import math
import statistics
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .domain import TelemetryReading, parse_datetime


def _as_reading(item: TelemetryReading | Mapping) -> TelemetryReading:
    return item if isinstance(item, TelemetryReading) else TelemetryReading.from_dict(item)


def _rolling(values: Sequence[float], window: int) -> list[dict[str, float]]:
    result: list[dict[str, float]] = []
    for i in range(len(values)):
        sample = values[max(0, i - window + 1) : i + 1]
        mean = statistics.fmean(sample)
        std = statistics.pstdev(sample) if len(sample) > 1 else 0.0
        low, high = min(sample), max(sample)
        result.append(
            {
                f"roll_mean_{window}": mean,
                f"roll_std_{window}": std,
                f"roll_min_{window}": low,
                f"roll_max_{window}": high,
                f"roll_range_{window}": high - low,
            }
        )
    return result


def _slope(values: Sequence[float]) -> float:
    if len(values) < 2:
        return 0.0
    x_mean = (len(values) - 1) / 2
    y_mean = statistics.fmean(values)
    denominator = sum((i - x_mean) ** 2 for i in range(len(values)))
    if not denominator:
        return 0.0
    return sum((i - x_mean) * (y - y_mean) for i, y in enumerate(values)) / denominator


def spectral_stats(values: Sequence[float]) -> dict[str, float]:
    """Return dominant frequency, energy, and entropy for a short signal.

    A direct DFT is used instead of requiring NumPy.  Signals shorter than four
    samples have no meaningful spectral features and return zeros.
    """
    n = len(values)
    if n < 4:
        return {"dominant_freq": 0.0, "spectral_energy": 0.0, "spectral_entropy": 0.0}
    mean = statistics.fmean(values)
    centered = [float(v) - mean for v in values]
    power: list[float] = []
    for k in range(n // 2 + 1):
        coefficient = sum(
            value * cmath.exp(-2j * math.pi * k * index / n) for index, value in enumerate(centered)
        )
        power.append(abs(coefficient) ** 2)
    total = sum(power)
    if total <= 0:
        return {"dominant_freq": 0.0, "spectral_energy": 0.0, "spectral_entropy": 0.0}
    # Ignore DC when selecting the dominant frequency.
    dominant = max(range(1, len(power)), key=lambda k: power[k]) if len(power) > 1 else 0
    probabilities = [p / total for p in power if p > 0]
    entropy = -sum(p * math.log2(p) for p in probabilities)
    return {
        "dominant_freq": dominant / n,
        "spectral_energy": total,
        "spectral_entropy": entropy,
    }


def rolling_features(
    readings: Iterable[TelemetryReading | Mapping],
    windows: Sequence[int] = (5, 10, 20),
    group_cols: Sequence[str] = ("machine_id", "sensor"),
) -> list[dict]:
    """Add causal rolling statistics and trend features to each reading.

    No future values are used: every feature at index *i* is computed from the
    current and previous samples only.
    """
    items = [_as_reading(r) for r in readings]
    groups: dict[tuple, list[TelemetryReading]] = defaultdict(list)
    for reading in items:
        key = tuple(getattr(reading, col) for col in group_cols)
        groups[key].append(reading)
    output: list[dict] = []
    for group in groups.values():
        group.sort(key=lambda r: r.time)
        values = [r.value for r in group]
        roll = {w: _rolling(values, w) for w in windows}
        ewma = 0.0
        previous: float | None = None
        acceleration_previous: float | None = None
        for i, reading in enumerate(group):
            value = reading.value
            ewma = value if i == 0 else 0.2 * value + 0.8 * ewma
            change = value - previous if previous is not None else 0.0
            acceleration = change - acceleration_previous if acceleration_previous is not None else 0.0
            row = reading.to_dict()
            row.update(
                {
                    "ewma_10": ewma,
                    "rate_of_change": change,
                    "acceleration": acceleration,
                }
            )
            for w in windows:
                row.update(roll[w][i])
                row[f"slope_{w}"] = _slope(values[max(0, i - w + 1) : i + 1])
            previous = value
            acceleration_previous = change
            output.append(row)
    return sorted(output, key=lambda r: (r["machine_id"], r["sensor"], r["time"]))


def spectral_features(readings: Iterable[TelemetryReading | Mapping], window: int = 50) -> list[dict]:
    """Add spectral features using a trailing window per machine and sensor."""
    items = [_as_reading(r) for r in readings]
    groups: dict[tuple[str, str], list[TelemetryReading]] = defaultdict(list)
    for reading in items:
        groups[(reading.machine_id, reading.sensor)].append(reading)
    output: list[dict] = []
    for group in groups.values():
        group.sort(key=lambda r: r.time)
        values = [r.value for r in group]
        for i, reading in enumerate(group):
            row = reading.to_dict()
            row.update(spectral_stats(values[max(0, i - window + 1) : i + 1]))
            output.append(row)
    return output


def feature_snapshot(
    readings: Iterable[TelemetryReading | Mapping],
    machine_id: str | None = None,
    time: datetime | None = None,
    include_rolling: bool = False,
) -> dict:
    """Build one model-ready feature dictionary from the latest readings.

    Rolling features are opt-in because offline training and live inference
    must use exactly the same feature contract.  The basic snapshot contains
    per-sensor values and aggregate statistics; callers can request causal
    rolling features for a feature-table snapshot.
    """
    items = [_as_reading(r) for r in readings]
    if not items:
        raise ValueError("at least one reading is required")
    selected_machine = machine_id or items[-1].machine_id
    items = [r for r in items if r.machine_id == selected_machine]
    if not items:
        raise ValueError(f"no readings for machine {selected_machine}")
    latest: dict[str, TelemetryReading] = {}
    for reading in sorted(items, key=lambda r: r.time):
        latest[reading.sensor] = reading
    sensors = {sensor: reading.value for sensor, reading in sorted(latest.items())}
    # Aggregate features are useful even when only a subset of sensors arrives.
    values = list(sensors.values())
    snapshot_time = time or max(r.time for r in items)
    features: dict[str, float | int | str] = {
        "machine_id": selected_machine,
        "time": snapshot_time.isoformat(),
        "sensor_count": len(sensors),
        "value_mean": statistics.fmean(values),
        "value_std": statistics.pstdev(values) if len(values) > 1 else 0.0,
        "value_min": min(values),
        "value_max": max(values),
    }
    features.update({f"sensor_{name}": value for name, value in sensors.items()})
    if include_rolling:
        # Add causal features for each sensor without mixing sensor scales.
        featured = rolling_features(items, windows=(5, 10))
        for row in featured:
            if parse_datetime(row["time"]) == max(r.time for r in items if r.sensor == row["sensor"]):
                for key, value in row.items():
                    if key.startswith(("roll_", "slope_", "ewma_", "rate_", "acceleration")):
                        features[f"{row['sensor']}_{key}"] = value
    return features


def add_rul_targets(readings: Iterable[TelemetryReading | Mapping]) -> list[dict]:
    """Attach remaining-cycle labels using unique timestamps per machine."""
    items = [_as_reading(r) for r in readings]
    times: dict[str, set[datetime]] = defaultdict(set)
    for reading in items:
        times[reading.machine_id].add(reading.time)
    maximum = {machine: max(values) for machine, values in times.items()}
    result = []
    for reading in items:
        row = reading.to_dict()
        row["rul"] = max(0, (maximum[reading.machine_id] - reading.time).total_seconds() / 3600)
        result.append(row)
    return result


def load_cmapss(path: str | Path, machine_prefix: str = "CMAPSS_UNIT") -> list[TelemetryReading]:
    """Load a C-MAPSS whitespace file into canonical long-form readings."""
    path = Path(path)
    if not path.exists() or path.stat().st_size == 0:
        return []
    rows: list[TelemetryReading] = []
    baseline = datetime(2025, 1, 1, tzinfo=timezone.utc)
    with path.open() as handle:
        for line in handle:
            fields = line.split()
            if len(fields) < 26:
                continue
            try:
                unit = int(fields[0])
                cycle = int(fields[1])
                values = [float(v) for v in fields[5:26]]
            except ValueError:
                continue
            timestamp = baseline + timedelta(hours=cycle)
            for sensor_index, value in enumerate(values, 1):
                rows.append(
                    TelemetryReading(timestamp, f"{machine_prefix}_{unit}", f"sensor_{sensor_index}", value)
                )
    return rows


def load_ai4i(path: str | Path) -> list[dict]:
    """Load AI4I CSV rows while preserving its failure labels."""
    path = Path(path)
    if not path.exists():
        return []
    with path.open(newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def split_by_machine(
    readings: Iterable[TelemetryReading | Mapping],
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> dict[str, list[TelemetryReading]]:
    """Leakage-safe split: a machine occurs in exactly one partition."""
    import random

    items = [_as_reading(r) for r in readings]
    machines = sorted({r.machine_id for r in items})
    random.Random(seed).shuffle(machines)
    n = len(machines)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))
    if n == 1:
        train_end, val_end = 1, 1
    assignments = {
        "train": set(machines[:train_end]),
        "val": set(machines[train_end:val_end]),
        "test": set(machines[val_end:]),
    }
    return {split: [r for r in items if r.machine_id in assigned] for split, assigned in assignments.items()}
