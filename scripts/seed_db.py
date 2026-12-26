#!/usr/bin/env python3
"""Seed the combined FactoryPulse demo database (idempotent)."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from factorypulse.demo import seed_demo, train_demo_model
from factorypulse.postgres import PostgresStorage
from factorypulse.storage import SQLiteStorage


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sqlite", default=os.environ.get("SQLITE_PATH", "factorypulse.db"))
    parser.add_argument("--database-url", default=os.environ.get("DATABASE_URL", ""))
    parser.add_argument("--periods", type=int, default=48)
    parser.add_argument("--no-history", action="store_true")
    parser.add_argument("--train", action="store_true", help="also train and save the demo ensemble")
    parser.add_argument("--model", default=os.environ.get("MODEL_PATH", "artifacts/models/ensemble.json"))
    args = parser.parse_args()
    storage = PostgresStorage(args.database_url) if args.database_url else SQLiteStorage(args.sqlite)
    try:
        result = seed_demo(storage, periods=args.periods, include_history=not args.no_history)
        if args.train:
            model = train_demo_model(storage, args.model)
            result["model"] = str(model.save(args.model))
        print(json.dumps(result, indent=2))
    finally:
        storage.close()


if __name__ == "__main__":
    main()
