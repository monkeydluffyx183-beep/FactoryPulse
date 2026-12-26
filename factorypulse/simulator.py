"""Dataset replayer and synthetic telemetry simulator.

Transports: ``storage`` (zero-config local), ``http`` (ingestion API), and
``mqtt`` (Mosquitto, when paho-mqtt is installed).
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
import urllib.request
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from .demo import generate_history
from .domain import TelemetryReading, utc_now
from .storage import SQLiteStorage
from .validation import validate_batch


class FaultInjector:
    def __init__(self, probability: float = 0.04, seed: int = 42) -> None:
        self.probability = probability
        self.random = random.Random(seed)

    def inject(self, reading: Mapping[str, Any]) -> dict[str, Any]:
        result = dict(reading)
        if self.random.random() < self.probability:
            factor = self.random.uniform(1.5, 3.0)
            result["value"] = float(result["value"]) * factor
            result["quality"] = max(0, int(result.get("quality", 100) - factor * 10))
        return result


class MemoryTransport:
    def __init__(self) -> None:
        self.payloads: list[list[dict[str, Any]]] = []

    def publish(self, payload: list[dict[str, Any]]) -> None:
        self.payloads.append(payload)


class HTTPTransport:
    def __init__(self, target_url: str, timeout: float = 10.0) -> None:
        self.target_url = target_url
        self.timeout = timeout

    def publish(self, payload: list[dict[str, Any]]) -> None:
        request = urllib.request.Request(
            self.target_url,
            data=json.dumps({"readings": payload}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            if response.status >= 300:
                raise RuntimeError(f"ingestion returned HTTP {response.status}")


class MQTTTransport:
    def __init__(self, broker: str, port: int, topic: str) -> None:
        try:
            import paho.mqtt.client as mqtt
        except ImportError as exc:
            raise RuntimeError("MQTT transport requires paho-mqtt") from exc
        self.topic = topic
        self.client = mqtt.Client(protocol=mqtt.MQTTv311)
        self.client.connect(broker, port, keepalive=60)
        self.client.loop_start()

    def publish(self, payload: list[dict[str, Any]]) -> None:
        self.client.publish(self.topic, json.dumps({"readings": payload}))

    def close(self) -> None:
        self.client.loop_stop()
        self.client.disconnect()


class StorageTransport:
    def __init__(self, storage: SQLiteStorage) -> None:
        self.storage = storage

    def publish(self, payload: list[dict[str, Any]]) -> None:
        valid, issues = validate_batch(payload)
        for issue in issues:
            self.storage.dead_letter(
                payload[issue.index] if issue.index < len(payload) else {}, "validation", issue.reason
            )
        self.storage.insert_telemetry(valid)


def load_readings(path: str | Path) -> list[TelemetryReading]:
    """Read canonical JSON, JSONL, or CSV without requiring pandas."""
    path = Path(path)
    if not path.exists():
        return []
    if path.suffix.lower() in {".jsonl", ".ndjson"}:
        return [
            TelemetryReading.from_dict(json.loads(line))
            for line in path.read_text().splitlines()
            if line.strip()
        ]
    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text())
        rows = data.get("readings", data) if isinstance(data, dict) else data
        return [TelemetryReading.from_dict(row) for row in rows]
    if path.suffix.lower() == ".csv":
        with path.open(newline="") as handle:
            return [TelemetryReading.from_dict(row) for row in csv.DictReader(handle)]
    raise ValueError(f"unsupported replay format: {path.suffix}; use JSON, JSONL, or CSV")


def replay(
    readings: Iterable[TelemetryReading],
    transport: Any,
    rate_hz: float = 2.0,
    injector: FaultInjector | None = None,
    once: bool = True,
) -> int:
    items = list(readings)
    if not items:
        return 0
    interval = 1.0 / max(rate_hz, 0.01)
    batch_size = max(1, min(10, len(items)))
    count = 0
    while True:
        for start in range(0, len(items), batch_size):
            payload = []
            for reading in items[start : start + batch_size]:
                row = reading.to_dict()
                if injector:
                    row = injector.inject(row)
                payload.append(row)
            transport.publish(payload)
            count += len(payload)
            time.sleep(interval)
        if once:
            break
    return count


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Replay FactoryPulse telemetry")
    parser.add_argument("--transport", choices=("storage", "http", "mqtt"), default="storage")
    parser.add_argument("--data", help="JSON, JSONL, or CSV replay file")
    parser.add_argument("--url", default="http://localhost:8000/api/v1/telemetry")
    parser.add_argument("--broker", default="localhost")
    parser.add_argument("--port", type=int, default=1883)
    parser.add_argument("--topic", default="factorypulse/telemetry")
    parser.add_argument("--rate", type=float, default=20.0)
    parser.add_argument("--periods", type=int, default=12)
    parser.add_argument("--loop", action="store_true")
    parser.add_argument("--no-faults", action="store_true")
    args = parser.parse_args(argv)
    if args.data:
        readings = load_readings(args.data)
    else:
        readings = [
            r
            for machine in ("CNC-07", "TURB-01", "BRG-04")
            for r in generate_history(machine, periods=args.periods)
        ]
    if args.transport == "storage":
        storage = SQLiteStorage()
        transport: Any = StorageTransport(storage)
    elif args.transport == "http":
        transport = HTTPTransport(args.url)
    else:
        transport = MQTTTransport(args.broker, args.port, args.topic)
    injector = None if args.no_faults else FaultInjector()
    try:
        count = 0
        if args.loop and not args.data:
            # Generate a fresh time window on every pass; replaying identical
            # timestamps would only produce duplicates in the repository.
            while True:
                fresh = [
                    r
                    for machine in ("CNC-07", "TURB-01", "BRG-04")
                    for r in generate_history(machine, periods=args.periods, start=utc_now())
                ]
                count += replay(fresh, transport, args.rate, injector, once=True)
        else:
            count = replay(readings, transport, args.rate, injector, once=not args.loop)
        print(f"Published {count} readings via {args.transport}")
    finally:
        if hasattr(transport, "close"):
            transport.close()


if __name__ == "__main__":
    main()
