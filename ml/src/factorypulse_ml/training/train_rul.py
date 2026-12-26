"""Train the RUL baseline from a canonical JSONL file or demo storage."""

import argparse
import json
from pathlib import Path

from factorypulse.demo import seed_demo, training_rows
from factorypulse.domain import TelemetryReading
from factorypulse.models import RULRegressor
from factorypulse.storage import SQLiteStorage


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sqlite", default="factorypulse.db")
    parser.add_argument("--output", default="artifacts/models/rul.json")
    args = parser.parse_args()
    storage = SQLiteStorage(args.sqlite)
    if not storage.list_machines():
        seed_demo(storage)
    readings = [TelemetryReading.from_dict(r) for r in storage.recent_telemetry(limit=10000)]
    model = RULRegressor().fit(training_rows(readings))
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(model.to_dict(), indent=2))
    print(path)


if __name__ == "__main__":
    main()
