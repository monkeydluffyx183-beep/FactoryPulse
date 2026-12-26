"""Canonical domain objects used by ingestion, ML, APIs, and the console."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timezone
from typing import Any


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def parse_datetime(value: Any) -> datetime:
    if isinstance(value, datetime):
        result = value
    elif isinstance(value, date):
        result = datetime.combine(value, datetime.min.time())
    else:
        text = str(value).strip()
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        result = datetime.fromisoformat(text)
    if result.tzinfo is None:
        result = result.replace(tzinfo=timezone.utc)
    return result.astimezone(timezone.utc)


def isoformat(value: datetime | None) -> str | None:
    if value is None:
        return None
    return parse_datetime(value).isoformat().replace("+00:00", "Z")


def _json_value(value: Any) -> Any:
    if isinstance(value, (datetime, date)):
        return isoformat(value) if isinstance(value, datetime) else value.isoformat()
    if isinstance(value, Mapping):
        return {str(k): _json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(v) for v in value]
    return value


def to_dict(value: Any) -> dict[str, Any]:
    return {k: _json_value(v) for k, v in asdict(value).items()}


@dataclass
class TelemetryReading:
    time: datetime
    machine_id: str
    sensor: str
    value: float
    quality: int = 100

    def __post_init__(self) -> None:
        self.time = parse_datetime(self.time)
        self.machine_id = str(self.machine_id).strip()
        self.sensor = str(self.sensor).strip()
        self.value = float(self.value)
        self.quality = int(self.quality)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TelemetryReading:
        """Accept the field names used by each of the source repositories."""
        timestamp = data.get("time", data.get("timestamp", data.get("ts")))
        machine = data.get("machine_id", data.get("machine", data.get("asset_id")))
        sensor = data.get("sensor", data.get("sensor_id", data.get("sensor_type")))
        if timestamp is None or machine is None or sensor is None or "value" not in data:
            raise ValueError("reading requires time, machine_id, sensor, and value")
        return cls(
            time=parse_datetime(timestamp),
            machine_id=str(machine),
            sensor=str(sensor),
            value=float(data["value"]),
            quality=int(data.get("quality", 100)),
        )

    def to_dict(self) -> dict[str, Any]:
        return to_dict(self)


@dataclass
class Machine:
    machine_id: str
    name: str = ""
    asset_type: str = "turbofan"
    location: str = "plant-1"
    install_date: date | str | None = None
    status: str = "active"
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.machine_id = str(self.machine_id)
        self.name = self.name or self.machine_id
        if isinstance(self.install_date, str):
            self.install_date = date.fromisoformat(self.install_date)

    def to_dict(self) -> dict[str, Any]:
        return to_dict(self)


@dataclass
class Prediction:
    time: datetime
    machine_id: str
    model_name: str = "ensemble"
    model_version: str = "1.0.0"
    anomaly_score: float | None = None
    rul_hours: float | None = None
    failure_prob: float | None = None
    failure_mode: str | None = None
    health_score: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.time = parse_datetime(self.time)

    def to_dict(self) -> dict[str, Any]:
        return to_dict(self)


@dataclass
class Alert:
    machine_id: str
    severity: str = "warning"
    alert_type: str = "anomaly"
    message: str = ""
    time: datetime = field(default_factory=utc_now)
    status: str = "open"
    id: int | None = None
    acknowledged: bool = False
    acknowledged_by: str | None = None
    acknowledged_at: datetime | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.time = parse_datetime(self.time)
        if self.acknowledged_at is not None:
            self.acknowledged_at = parse_datetime(self.acknowledged_at)

    def to_dict(self) -> dict[str, Any]:
        return to_dict(self)


@dataclass
class WorkOrder:
    machine_id: str
    title: str
    diagnosis: str
    recommended_action: str
    priority: str = "medium"
    parts_needed: list[dict[str, Any]] = field(default_factory=list)
    citations: list[dict[str, Any]] = field(default_factory=list)
    status: str = "draft"
    created_by: str = "copilot"
    id: int | None = None
    alert_id: int | None = None
    created_at: datetime = field(default_factory=utc_now)

    def to_dict(self) -> dict[str, Any]:
        return to_dict(self)
