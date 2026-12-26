#!/usr/bin/env python3
"""Train and evaluate the serializable FactoryPulse baseline ensemble."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from factorypulse.demo import seed_demo, training_rows
from factorypulse.domain import TelemetryReading, parse_datetime
from factorypulse.features import split_by_machine
from factorypulse.models import EnsembleModel, classification_metrics, regression_metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sqlite", default=os.environ.get("SQLITE_PATH", "factorypulse.db"))
    parser.add_argument("--model", default=os.environ.get("MODEL_PATH", "artifacts/models/ensemble.json"))
    parser.add_argument("--seed-demo", action="store_true")
    parser.add_argument("--mlflow", action="store_true", help="log the run to MLFLOW_TRACKING_URI")
    args = parser.parse_args()
    from factorypulse.storage import SQLiteStorage

    storage = SQLiteStorage(args.sqlite)
    if args.seed_demo or not storage.list_machines():
        seed_demo(storage)
    readings = [
        TelemetryReading(parse_datetime(r["time"]), r["machine_id"], r["sensor"], r["value"], r["quality"])
        for r in storage.recent_telemetry(limit=10000)
    ]
    rows = training_rows(readings)
    splits = split_by_machine(readings)
    train_ids = {r.machine_id for r in splits["train"]}
    train_rows = [r for r in rows if r["machine_id"] in train_ids]
    test_rows = [r for r in rows if r["machine_id"] not in train_ids]
    model = EnsembleModel(version="baseline-1.0.0").fit(readings, train_rows or rows)
    model.save(args.model)
    metrics = {"rows": len(rows), "train_rows": len(train_rows), "test_rows": len(test_rows)}
    if test_rows:
        actual_rul = [r["rul"] for r in test_rows]
        predicted_rul = [model.rul.predict(r) for r in test_rows]
        metrics["rul"] = regression_metrics(actual_rul, predicted_rul)
        actual_labels = [r["failure_mode"] for r in test_rows]
        predicted_labels = [model.classifier.predict(r)["failure_mode"] for r in test_rows]
        metrics["failure"] = classification_metrics(actual_labels, predicted_labels)
    from factorypulse.registry import track_training

    tracking = track_training(
        args.model, metrics, enabled=args.mlflow, tracking_uri=os.environ.get("MLFLOW_TRACKING_URI")
    )
    print(json.dumps({"model": args.model, "metrics": metrics, "tracking": tracking}, indent=2))


if __name__ == "__main__":
    main()
