#!/usr/bin/env python3
"""Run the complete in-process FactoryPulse demo."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from factorypulse.demo import run_demo
from factorypulse.postgres import PostgresStorage
from factorypulse.storage import SQLiteStorage


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sqlite", default=os.environ.get("SQLITE_PATH", "factorypulse.db"))
    parser.add_argument("--database-url", default=os.environ.get("DATABASE_URL", ""))
    parser.add_argument("--model", default=os.environ.get("MODEL_PATH", "artifacts/models/ensemble.json"))
    args = parser.parse_args()
    storage = PostgresStorage(args.database_url) if args.database_url else SQLiteStorage(args.sqlite)
    try:
        result = run_demo(storage, args.model)
        # Keep the command output concise while retaining machine predictions.
        print(
            json.dumps(
                {
                    "seed": result["seed"],
                    "model": result["model"],
                    "stats": result["stats"],
                    "predictions": [
                        {
                            k: p[k]
                            for k in (
                                "machine_id",
                                "anomaly_score",
                                "rul_hours",
                                "failure_mode",
                                "health_score",
                            )
                        }
                        for p in result["predictions"]
                    ],
                },
                indent=2,
            )
        )
    finally:
        storage.close()


if __name__ == "__main__":
    main()
