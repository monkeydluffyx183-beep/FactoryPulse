"""Persistence adapters.

SQLite is the default for local demos and tests because it has no external
services to start.  The SQL schema in ``scripts/init_db.sql`` is the canonical
PostgreSQL/TimescaleDB deployment schema; ``PostgresStorage`` provides the same
application interface when psycopg2 is installed.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Iterable, Sequence
from datetime import date, datetime
from pathlib import Path
from typing import Any

from .domain import (
    Alert,
    Machine,
    Prediction,
    TelemetryReading,
    WorkOrder,
    isoformat,
    parse_datetime,
    utc_now,
)

SCHEMA = """
CREATE TABLE IF NOT EXISTS machines (
    machine_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    asset_type TEXT NOT NULL DEFAULT 'turbofan',
    location TEXT NOT NULL DEFAULT 'plant-1',
    install_date TEXT,
    status TEXT NOT NULL DEFAULT 'active',
    metadata TEXT NOT NULL DEFAULT '{}'
);
CREATE TABLE IF NOT EXISTS sensors (
    sensor_id TEXT PRIMARY KEY,
    machine_id TEXT NOT NULL,
    sensor_type TEXT NOT NULL,
    unit TEXT,
    min_valid REAL,
    max_valid REAL,
    UNIQUE(machine_id, sensor_type)
);
CREATE TABLE IF NOT EXISTS telemetry (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    time TEXT NOT NULL,
    machine_id TEXT NOT NULL,
    sensor TEXT NOT NULL,
    value REAL NOT NULL,
    quality INTEGER NOT NULL DEFAULT 100
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_telemetry_unique
    ON telemetry(machine_id, sensor, time);
CREATE INDEX IF NOT EXISTS idx_telemetry_machine_time
    ON telemetry(machine_id, time DESC);
CREATE TABLE IF NOT EXISTS feature_snapshots (
    time TEXT NOT NULL,
    machine_id TEXT NOT NULL,
    features TEXT NOT NULL,
    PRIMARY KEY(machine_id, time)
);
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    time TEXT NOT NULL,
    machine_id TEXT NOT NULL,
    model_name TEXT NOT NULL,
    model_version TEXT NOT NULL,
    anomaly_score REAL,
    rul_hours REAL,
    failure_prob REAL,
    failure_mode TEXT,
    health_score REAL,
    metadata TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS idx_predictions_machine_time
    ON predictions(machine_id, time DESC);
CREATE TABLE IF NOT EXISTS alerts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    time TEXT NOT NULL,
    machine_id TEXT NOT NULL,
    severity TEXT NOT NULL,
    alert_type TEXT NOT NULL,
    message TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'open',
    acknowledged INTEGER NOT NULL DEFAULT 0,
    acknowledged_by TEXT,
    acknowledged_at TEXT,
    metadata TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS idx_alerts_open ON alerts(machine_id, status);
CREATE TABLE IF NOT EXISTS work_orders (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    alert_id INTEGER,
    machine_id TEXT NOT NULL,
    title TEXT NOT NULL,
    diagnosis TEXT NOT NULL,
    recommended_action TEXT NOT NULL,
    priority TEXT NOT NULL DEFAULT 'medium',
    parts_needed TEXT NOT NULL DEFAULT '[]',
    citations TEXT NOT NULL DEFAULT '[]',
    status TEXT NOT NULL DEFAULT 'draft',
    created_by TEXT NOT NULL DEFAULT 'copilot',
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT UNIQUE NOT NULL,
    password_hash TEXT NOT NULL,
    role TEXT NOT NULL,
    full_name TEXT
);
CREATE TABLE IF NOT EXISTS audit_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    user_id INTEGER,
    action TEXT NOT NULL,
    resource_type TEXT,
    resource_id TEXT,
    detail TEXT NOT NULL DEFAULT '{}'
);
CREATE TABLE IF NOT EXISTS drift_reports (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    model_name TEXT,
    model_version TEXT,
    feature_name TEXT,
    metric_type TEXT NOT NULL,
    metric_value REAL NOT NULL,
    threshold REAL NOT NULL,
    is_drift INTEGER NOT NULL,
    detail TEXT NOT NULL DEFAULT '{}'
);
CREATE TABLE IF NOT EXISTS dead_letter (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    received_at TEXT NOT NULL,
    raw_payload TEXT NOT NULL,
    reason_code TEXT NOT NULL,
    reason_detail TEXT
);
"""


def _json_load(value: Any, default: Any) -> Any:
    if value is None or value == "":
        return default
    if isinstance(value, (dict, list)):
        return value
    try:
        return json.loads(value)
    except (TypeError, ValueError):
        return default


def _machine_from_row(row: sqlite3.Row | dict) -> Machine:
    return Machine(
        machine_id=row["machine_id"],
        name=row["name"],
        asset_type=row["asset_type"],
        location=row["location"],
        install_date=row["install_date"],
        status=row["status"],
        metadata=_json_load(row["metadata"], {}),
    )


def _prediction_from_row(row: sqlite3.Row | dict) -> Prediction:
    return Prediction(
        time=parse_datetime(row["time"]),
        machine_id=row["machine_id"],
        model_name=row["model_name"],
        model_version=row["model_version"],
        anomaly_score=row["anomaly_score"],
        rul_hours=row["rul_hours"],
        failure_prob=row["failure_prob"],
        failure_mode=row["failure_mode"],
        health_score=row["health_score"],
        metadata=_json_load(row["metadata"], {}),
    )


def _alert_from_row(row: sqlite3.Row | dict) -> Alert:
    return Alert(
        id=row["id"],
        time=parse_datetime(row["time"]),
        machine_id=row["machine_id"],
        severity=row["severity"],
        alert_type=row["alert_type"],
        message=row["message"],
        status=row["status"],
        acknowledged=bool(row["acknowledged"]),
        acknowledged_by=row["acknowledged_by"],
        acknowledged_at=parse_datetime(row["acknowledged_at"]) if row["acknowledged_at"] else None,
        metadata=_json_load(row["metadata"], {}),
    )


def _work_order_from_row(row: sqlite3.Row | dict) -> WorkOrder:
    return WorkOrder(
        id=row["id"],
        alert_id=row["alert_id"],
        machine_id=row["machine_id"],
        title=row["title"],
        diagnosis=row["diagnosis"],
        recommended_action=row["recommended_action"],
        priority=row["priority"],
        parts_needed=_json_load(row["parts_needed"], []),
        citations=_json_load(row["citations"], []),
        status=row["status"],
        created_by=row["created_by"],
        created_at=parse_datetime(row["created_at"]),
    )


class SQLiteStorage:
    """Small, thread-safe SQLite implementation of the application repository."""

    def __init__(self, path: str | Path = "factorypulse.db") -> None:
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA foreign_keys = ON")
            if self.path != ":memory:":
                self._conn.execute("PRAGMA journal_mode = WAL")
            self._conn.executescript(SCHEMA)
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> SQLiteStorage:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def _execute(self, sql: str, params: Sequence[Any] = ()) -> sqlite3.Cursor:
        with self._lock:
            cursor = self._conn.execute(sql, params)
            self._conn.commit()
            return cursor

    def _fetchall(self, sql: str, params: Sequence[Any] = ()) -> list[sqlite3.Row]:
        with self._lock:
            return list(self._conn.execute(sql, params).fetchall())

    def _fetchone(self, sql: str, params: Sequence[Any] = ()) -> sqlite3.Row | None:
        with self._lock:
            return self._conn.execute(sql, params).fetchone()

    # ----- assets and sensors -------------------------------------------------
    def upsert_machine(self, machine: Machine) -> None:
        self._execute(
            """INSERT INTO machines(machine_id,name,asset_type,location,install_date,status,metadata)
               VALUES(?,?,?,?,?,?,?)
               ON CONFLICT(machine_id) DO UPDATE SET name=excluded.name,
               asset_type=excluded.asset_type, location=excluded.location,
               install_date=excluded.install_date, status=excluded.status, metadata=excluded.metadata""",
            (
                machine.machine_id,
                machine.name,
                machine.asset_type,
                machine.location,
                machine.install_date.isoformat()
                if isinstance(machine.install_date, date)
                else machine.install_date,
                machine.status,
                json.dumps(machine.metadata),
            ),
        )

    def list_machines(self) -> list[Machine]:
        return [_machine_from_row(r) for r in self._fetchall("SELECT * FROM machines ORDER BY machine_id")]

    def get_machine(self, machine_id: str) -> Machine | None:
        row = self._fetchone("SELECT * FROM machines WHERE machine_id=?", (machine_id,))
        return _machine_from_row(row) if row else None

    def upsert_sensor(
        self,
        sensor_id: str,
        machine_id: str,
        sensor_type: str,
        unit: str,
        min_valid: float | None = None,
        max_valid: float | None = None,
    ) -> None:
        self._execute(
            """INSERT INTO sensors(sensor_id,machine_id,sensor_type,unit,min_valid,max_valid)
               VALUES(?,?,?,?,?,?) ON CONFLICT(sensor_id) DO UPDATE SET
               machine_id=excluded.machine_id,sensor_type=excluded.sensor_type,unit=excluded.unit,
               min_valid=excluded.min_valid,max_valid=excluded.max_valid""",
            (sensor_id, machine_id, sensor_type, unit, min_valid, max_valid),
        )

    def list_sensors(self, machine_id: str | None = None) -> list[dict[str, Any]]:
        if machine_id:
            rows = self._fetchall(
                "SELECT * FROM sensors WHERE machine_id=? ORDER BY sensor_type", (machine_id,)
            )
        else:
            rows = self._fetchall("SELECT * FROM sensors ORDER BY machine_id,sensor_type")
        return [dict(r) for r in rows]

    # ----- telemetry ----------------------------------------------------------
    def insert_telemetry(self, readings: Iterable[TelemetryReading]) -> dict[str, int]:
        accepted = duplicates = 0
        with self._lock:
            for reading in readings:
                cursor = self._conn.execute(
                    """INSERT OR IGNORE INTO telemetry(time,machine_id,sensor,value,quality)
                       VALUES(?,?,?,?,?)""",
                    (
                        isoformat(reading.time),
                        reading.machine_id,
                        reading.sensor,
                        reading.value,
                        reading.quality,
                    ),
                )
                if cursor.rowcount:
                    accepted += 1
                else:
                    duplicates += 1
            self._conn.commit()
        return {"accepted": accepted, "duplicates": duplicates}

    def dead_letter(self, payload: Any, reason_code: str, reason_detail: str = "") -> int:
        cursor = self._execute(
            "INSERT INTO dead_letter(received_at,raw_payload,reason_code,reason_detail) VALUES(?,?,?,?)",
            (isoformat(utc_now()), json.dumps(payload, default=str), reason_code, reason_detail),
        )
        return int(cursor.lastrowid or 0)

    def list_dead_letters(self, limit: int = 100) -> list[dict[str, Any]]:
        return [
            dict(r) for r in self._fetchall("SELECT * FROM dead_letter ORDER BY id DESC LIMIT ?", (limit,))
        ]

    def recent_telemetry(self, machine_id: str | None = None, limit: int = 500) -> list[dict[str, Any]]:
        limit = max(1, min(int(limit), 10000))
        if machine_id:
            rows = self._fetchall(
                "SELECT * FROM telemetry WHERE machine_id=? ORDER BY time DESC,id DESC LIMIT ?",
                (machine_id, limit),
            )
        else:
            rows = self._fetchall("SELECT * FROM telemetry ORDER BY time DESC,id DESC LIMIT ?", (limit,))
        return [dict(r) for r in rows]

    def latest_readings(self, machine_id: str) -> list[TelemetryReading]:
        rows = self._fetchall(
            "SELECT * FROM telemetry WHERE machine_id=? ORDER BY time DESC,id DESC LIMIT 5000", (machine_id,)
        )
        latest: dict[str, TelemetryReading] = {}
        for row in rows:
            sensor = row["sensor"]
            if sensor not in latest:
                latest[sensor] = TelemetryReading(
                    time=parse_datetime(row["time"]),
                    machine_id=row["machine_id"],
                    sensor=sensor,
                    value=float(row["value"]),
                    quality=int(row["quality"]),
                )
        return sorted(latest.values(), key=lambda r: r.sensor)

    def telemetry_history(
        self, machine_id: str, sensor: str | None = None, limit: int = 1000
    ) -> list[TelemetryReading]:
        if sensor:
            rows = self._fetchall(
                "SELECT * FROM telemetry WHERE machine_id=? AND sensor=? ORDER BY time DESC LIMIT ?",
                (machine_id, sensor, max(1, min(limit, 10000))),
            )
        else:
            rows = self._fetchall(
                "SELECT * FROM telemetry WHERE machine_id=? ORDER BY time DESC LIMIT ?",
                (machine_id, max(1, min(limit, 10000))),
            )
        result = [
            TelemetryReading(
                parse_datetime(r["time"]), r["machine_id"], r["sensor"], r["value"], r["quality"]
            )
            for r in rows
        ]
        return list(reversed(result))

    # ----- features and predictions ------------------------------------------
    def save_features(self, time: datetime, machine_id: str, features: dict[str, Any]) -> None:
        self._execute(
            """INSERT INTO feature_snapshots(time,machine_id,features) VALUES(?,?,?)
               ON CONFLICT(machine_id,time) DO UPDATE SET features=excluded.features""",
            (isoformat(time), machine_id, json.dumps(features, default=str)),
        )

    def latest_features(self, machine_id: str) -> dict[str, Any] | None:
        row = self._fetchone(
            "SELECT * FROM feature_snapshots WHERE machine_id=? ORDER BY time DESC LIMIT 1", (machine_id,)
        )
        return _json_load(row["features"], {}) if row else None

    def save_prediction(self, prediction: Prediction) -> int:
        cursor = self._execute(
            """INSERT INTO predictions(time,machine_id,model_name,model_version,anomaly_score,rul_hours,
               failure_prob,failure_mode,health_score,metadata) VALUES(?,?,?,?,?,?,?,?,?,?)""",
            (
                isoformat(prediction.time),
                prediction.machine_id,
                prediction.model_name,
                prediction.model_version,
                prediction.anomaly_score,
                prediction.rul_hours,
                prediction.failure_prob,
                prediction.failure_mode,
                prediction.health_score,
                json.dumps(prediction.metadata),
            ),
        )
        return int(cursor.lastrowid or 0)

    def list_predictions(self, machine_id: str | None = None, limit: int = 100) -> list[Prediction]:
        limit = max(1, min(int(limit), 1000))
        if machine_id:
            rows = self._fetchall(
                "SELECT * FROM predictions WHERE machine_id=? ORDER BY time DESC LIMIT ?", (machine_id, limit)
            )
        else:
            rows = self._fetchall("SELECT * FROM predictions ORDER BY time DESC LIMIT ?", (limit,))
        return [_prediction_from_row(r) for r in rows]

    # ----- alerts -------------------------------------------------------------
    def create_alert(self, alert: Alert) -> tuple[int, bool]:
        existing = self._fetchone(
            "SELECT id FROM alerts WHERE machine_id=? AND alert_type=? AND status IN ('open','acknowledged') ORDER BY id DESC LIMIT 1",
            (alert.machine_id, alert.alert_type),
        )
        if existing:
            return int(existing["id"]), False
        cursor = self._execute(
            """INSERT INTO alerts(time,machine_id,severity,alert_type,message,status,acknowledged,
               acknowledged_by,acknowledged_at,metadata) VALUES(?,?,?,?,?,?,?,?,?,?)""",
            (
                isoformat(alert.time),
                alert.machine_id,
                alert.severity,
                alert.alert_type,
                alert.message,
                alert.status,
                int(alert.acknowledged),
                alert.acknowledged_by,
                isoformat(alert.acknowledged_at),
                json.dumps(alert.metadata),
            ),
        )
        return int(cursor.lastrowid or 0), True

    def list_alerts(
        self, machine_id: str | None = None, status: str | None = None, limit: int = 100
    ) -> list[Alert]:
        clauses: list[str] = []
        params: list[Any] = []
        if machine_id:
            clauses.append("machine_id=?")
            params.append(machine_id)
        if status:
            clauses.append("status=?")
            params.append(status)
        where = " WHERE " + " AND ".join(clauses) if clauses else ""
        params.append(max(1, min(int(limit), 1000)))
        rows = self._fetchall(f"SELECT * FROM alerts{where} ORDER BY time DESC,id DESC LIMIT ?", params)
        return [_alert_from_row(r) for r in rows]

    def list_active_alerts(self, machine_id: str | None = None) -> list[Alert]:
        """Return unresolved alerts, including operator-acknowledged ones."""
        alerts = self.list_alerts(machine_id=machine_id, status="open")
        alerts += self.list_alerts(machine_id=machine_id, status="acknowledged")
        return sorted(alerts, key=lambda alert: (alert.time, alert.id or 0), reverse=True)

    def get_alert(self, alert_id: int) -> Alert | None:
        row = self._fetchone("SELECT * FROM alerts WHERE id=?", (alert_id,))
        return _alert_from_row(row) if row else None

    def acknowledge_alert(self, alert_id: int, user: str = "operator") -> Alert | None:
        now = isoformat(utc_now())
        self._execute(
            """UPDATE alerts SET acknowledged=1,status='acknowledged',acknowledged_by=?,acknowledged_at=?
               WHERE id=?""",
            (user, now, alert_id),
        )
        return self.get_alert(alert_id)

    def close_alert(self, alert_id: int) -> Alert | None:
        self._execute("UPDATE alerts SET status='closed' WHERE id=?", (alert_id,))
        return self.get_alert(alert_id)

    # ----- work orders, users, audit, drift ----------------------------------
    def create_work_order(self, order: WorkOrder) -> int:
        cursor = self._execute(
            """INSERT INTO work_orders(alert_id,machine_id,title,diagnosis,recommended_action,priority,
               parts_needed,citations,status,created_by,created_at) VALUES(?,?,?,?,?,?,?,?,?,?,?)""",
            (
                order.alert_id,
                order.machine_id,
                order.title,
                order.diagnosis,
                order.recommended_action,
                order.priority,
                json.dumps(order.parts_needed),
                json.dumps(order.citations),
                order.status,
                order.created_by,
                isoformat(order.created_at),
            ),
        )
        return int(cursor.lastrowid or 0)

    def list_work_orders(self, machine_id: str | None = None, limit: int = 100) -> list[WorkOrder]:
        if machine_id:
            rows = self._fetchall(
                "SELECT * FROM work_orders WHERE machine_id=? ORDER BY created_at DESC LIMIT ?",
                (machine_id, limit),
            )
        else:
            rows = self._fetchall("SELECT * FROM work_orders ORDER BY created_at DESC LIMIT ?", (limit,))
        return [_work_order_from_row(r) for r in rows]

    def upsert_user(self, username: str, password_hash: str, role: str, full_name: str = "") -> None:
        self._execute(
            """INSERT INTO users(username,password_hash,role,full_name) VALUES(?,?,?,?)
               ON CONFLICT(username) DO UPDATE SET role=excluded.role,full_name=excluded.full_name""",
            (username, password_hash, role, full_name),
        )

    def audit(
        self,
        action: str,
        resource_type: str = "",
        resource_id: str = "",
        user_id: int | None = None,
        detail: dict[str, Any] | None = None,
    ) -> None:
        self._execute(
            "INSERT INTO audit_log(ts,user_id,action,resource_type,resource_id,detail) VALUES(?,?,?,?,?,?)",
            (isoformat(utc_now()), user_id, action, resource_type, resource_id, json.dumps(detail or {})),
        )

    def record_drift(
        self,
        model_name: str,
        model_version: str,
        feature_name: str,
        metric_type: str,
        metric_value: float,
        threshold: float,
        is_drift: bool,
        detail: dict[str, Any] | None = None,
    ) -> int:
        cursor = self._execute(
            """INSERT INTO drift_reports(ts,model_name,model_version,feature_name,metric_type,metric_value,
               threshold,is_drift,detail) VALUES(?,?,?,?,?,?,?,?,?)""",
            (
                isoformat(utc_now()),
                model_name,
                model_version,
                feature_name,
                metric_type,
                metric_value,
                threshold,
                int(is_drift),
                json.dumps(detail or {}),
            ),
        )
        return int(cursor.lastrowid or 0)

    def list_drift(self, limit: int = 100) -> list[dict[str, Any]]:
        return [
            dict(r) for r in self._fetchall("SELECT * FROM drift_reports ORDER BY id DESC LIMIT ?", (limit,))
        ]

    def stats(self) -> dict[str, Any]:
        tables = ["machines", "sensors", "telemetry", "predictions", "alerts", "work_orders", "drift_reports"]
        counts = {table: int(self._fetchone(f"SELECT COUNT(*) AS n FROM {table}")["n"]) for table in tables}
        counts["open_alerts"] = int(
            self._fetchone("SELECT COUNT(*) AS n FROM alerts WHERE status IN ('open','acknowledged')")["n"]
        )
        return counts

    def health(self) -> dict[str, Any]:
        try:
            self._fetchone("SELECT 1 AS ok")
            return {"status": "ok", "storage": "sqlite", "database_connected": True}
        except Exception as exc:  # pragma: no cover - defensive health path
            return {"status": "degraded", "storage": "sqlite", "database_connected": False, "error": str(exc)}


# A concise name for applications and tests.
Storage = SQLiteStorage


def create_storage(path: str | None = None) -> SQLiteStorage:
    """Create the default local repository.

    PostgreSQL is intentionally selected explicitly through
    ``factorypulse.postgres.create_postgres_storage`` so a missing optional
    driver never prevents the local demo from starting.
    """
    return SQLiteStorage(path or "factorypulse.db")
