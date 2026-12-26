"""Train and save the anomaly baseline."""

import argparse
import json

from factorypulse.demo import seed_demo
from factorypulse.models import AnomalyDetector
from factorypulse.storage import SQLiteStorage


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sqlite", default="factorypulse.db")
    parser.add_argument("--output", default="artifacts/models/anomaly.json")
    args = parser.parse_args()
    storage = SQLiteStorage(args.sqlite)
    if not storage.list_machines():
        seed_demo(storage)
    readings = [r for r in storage.recent_telemetry(limit=10000)]
    from factorypulse.domain import TelemetryReading

    model = AnomalyDetector().fit(TelemetryReading.from_dict(r) for r in readings)
    from pathlib import Path

    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(model.to_dict(), indent=2))
    print(path)


if __name__ == "__main__":
    main()
