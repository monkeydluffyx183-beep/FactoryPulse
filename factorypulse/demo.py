"""Reproducible demo fleet and model training utilities."""

from __future__ import annotations

import hashlib
import math
import random
from collections.abc import Iterable
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .alerts import HysteresisAlertEngine, process_prediction
from .domain import Machine, TelemetryReading
from .features import feature_snapshot
from .models import EnsembleModel
from .storage import SQLiteStorage
from .validation import SENSOR_SPECS

DEMO_MACHINES = (
    ("CNC-07", "CNC Mill 07", "CNC_Mill", "Plant-A / Bay-3"),
    ("CNC-12", "CNC Mill 12", "CNC_Mill", "Plant-A / Bay-5"),
    ("TURB-01", "Turbofan 01", "Turbofan", "Plant-B / Engine-Bay"),
    ("TURB-02", "Turbofan 02", "Turbofan", "Plant-B / Engine-Bay"),
    ("BRG-04", "Bearing Rig 04", "Bearing_Rig", "Plant-A / Test-Lab"),
    ("PUMP-09", "Centrifugal Pump 09", "Centrifugal_Pump", "Plant-C / Utility"),
    # C-MAPSS-style assets from the data-loader fork are retained as a second
    # fleet so both seed styles can be explored in one console.
    ("CMAPSS_UNIT_1", "Turbofan Engine 1", "turbofan", "plant-1/bay-2"),
    ("CMAPSS_UNIT_2", "Turbofan Engine 2", "turbofan", "plant-1/bay-3"),
)

DEMO_USERS = (
    ("tech_arun", "technician", "Arun Kumar"),
    ("eng_priya", "engineer", "Priya Sharma"),
    ("mgr_raj", "manager", "Raj Patel"),
    ("ds_meera", "data_scientist", "Meera Nair"),
    ("admin_sys", "admin", "System Admin"),
)


def _password_hash(password: str = "factorypulse_demo") -> str:
    # PBKDF2 is available in the standard library and avoids storing a fake or
    # plaintext password hash in the seed data.
    salt = b"factorypulse-local-demo-salt"
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 120_000)
    return f"pbkdf2_sha256$120000${salt.hex()}${digest.hex()}"


def generate_history(
    machine_id: str, periods: int = 48, degraded: bool = False, start: datetime | None = None
) -> list[TelemetryReading]:
    """Generate a small deterministic multi-sensor time series."""
    rng = random.Random(machine_id)
    # A fixed epoch makes repeated seeds idempotent.  Live simulation passes
    # an explicit current start time when it needs fresh timestamps.
    start = start or datetime(2026, 1, 1, tzinfo=timezone.utc)
    readings: list[TelemetryReading] = []
    for index in range(periods):
        timestamp = start + timedelta(minutes=30 * index)
        progress = index / max(1, periods - 1)
        for sensor, (_, low, high) in SENSOR_SPECS.items():
            span = high - low
            if sensor == "temperature":
                base = low + span * (0.48 + 0.03 * math.sin(index / 5))
                if degraded:
                    base += span * 0.20 * progress
            elif sensor == "vibration":
                base = span * (0.18 + 0.02 * math.cos(index / 4))
                if degraded:
                    base += span * 0.35 * progress
            elif sensor == "pressure":
                base = span * 0.35 + 2 * math.sin(index / 7)
            elif sensor == "rpm":
                base = 1800 + 80 * math.sin(index / 6)
            else:
                base = 12 + index % 3
            value = base + rng.gauss(0, max(span * 0.006, 0.01))
            value = min(high, max(low, value))
            quality = 100 if rng.random() > 0.015 else 70
            readings.append(TelemetryReading(timestamp, machine_id, sensor, value, quality))
    return readings


def seed_demo(storage: SQLiteStorage, periods: int = 48, include_history: bool = True) -> dict[str, int]:
    """Idempotently seed assets, sensor metadata, users, and demo telemetry."""
    for index, (machine_id, name, asset_type, location) in enumerate(DEMO_MACHINES):
        storage.upsert_machine(Machine(machine_id, name, asset_type, location, f"2024-01-{index + 1:02d}"))
        for sensor, (unit, low, high) in SENSOR_SPECS.items():
            storage.upsert_sensor(f"{machine_id}_{sensor}", machine_id, sensor, unit, low, high)
    for username, role, full_name in DEMO_USERS:
        storage.upsert_user(username, _password_hash(), role, full_name)
    if include_history:
        for machine_id, *_rest in DEMO_MACHINES:
            # One degraded bearing rig makes the alert and copilot paths visible.
            readings = generate_history(machine_id, periods=periods, degraded=(machine_id == "BRG-04"))
            storage.insert_telemetry(readings)
    storage.audit("demo_seeded", "system", "demo", detail={"periods": periods})
    return {
        "machines": len(DEMO_MACHINES),
        "users": len(DEMO_USERS),
        "telemetry": storage.stats()["telemetry"],
    }


def training_rows(readings: Iterable[TelemetryReading]) -> list[dict]:
    """Create one feature row per machine/timestamp without quadratic work."""
    from collections import defaultdict

    groups: dict[tuple[str, datetime], list[TelemetryReading]] = defaultdict(list)
    for reading in readings:
        groups[(reading.machine_id, reading.time)].append(reading)
    latest_by_machine: dict[str, datetime] = {}
    for machine_id, timestamp in groups:
        latest_by_machine[machine_id] = max(timestamp, latest_by_machine.get(machine_id, timestamp))
    rows: list[dict] = []
    for (machine_id, timestamp), group in sorted(groups.items(), key=lambda item: (item[0][0], item[0][1])):
        row = feature_snapshot(group, machine_id=machine_id, time=timestamp)
        row["rul"] = max(0.0, (latest_by_machine[machine_id] - timestamp).total_seconds() / 3600)
        # The demo fleet represents assets with different remaining-life
        # horizons.  The bearing rig is run towards failure; the other assets
        # have a 168-hour planning horizon.  These are synthetic labels, not
        # measurements from a real plant.
        if machine_id != "BRG-04":
            row["rul"] += 168.0
        # Demo labels are explicitly synthetic; real training jobs should use
        # AI4I/IMS labels instead of these values.
        row["failure_mode"] = "bearing_wear" if machine_id == "BRG-04" else "normal"
        rows.append(row)
    return rows


def parse_time(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def train_demo_model(
    storage: SQLiteStorage, model_path: str | Path = "artifacts/models/ensemble.json"
) -> EnsembleModel:
    readings = [
        TelemetryReading(parse_time(r["time"]), r["machine_id"], r["sensor"], r["value"], r["quality"])
        for r in storage.recent_telemetry(limit=10000)
    ]
    if not readings:
        readings = [
            reading for machine in DEMO_MACHINES for reading in generate_history(machine[0], periods=24)
        ]
    rows = training_rows(readings)
    model = EnsembleModel(version="demo-1.0.0").fit(readings, rows)
    model.save(model_path)
    return model


def load_or_train_model(
    storage: SQLiteStorage, model_path: str | Path = "artifacts/models/ensemble.json"
) -> EnsembleModel:
    path = Path(model_path)
    if path.exists():
        return EnsembleModel.load(path)
    return train_demo_model(storage, path)


def run_demo(storage: SQLiteStorage, model_path: str | Path = "artifacts/models/ensemble.json") -> dict:
    seeded = seed_demo(storage)
    model = train_demo_model(storage, model_path)
    predictions = []
    alert_engine = HysteresisAlertEngine()
    for machine in storage.list_machines():
        readings = storage.latest_readings(machine.machine_id)
        if not readings:
            continue
        prediction = model.predict(machine.machine_id, readings)
        process_prediction(storage, prediction, alert_engine)
        predictions.append(prediction.to_dict())
    return {"seed": seeded, "model": str(model_path), "predictions": predictions, "stats": storage.stats()}
