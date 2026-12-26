"""Command line entrypoint for the complete in-process demo."""

from __future__ import annotations

import argparse

from .demo import run_demo
from .storage import SQLiteStorage


def main() -> None:
    parser = argparse.ArgumentParser(prog="factorypulse-demo")
    parser.add_argument("--sqlite", default="factorypulse.db")
    parser.add_argument("--model", default="artifacts/models/ensemble.json")
    args = parser.parse_args()
    storage = SQLiteStorage(args.sqlite)
    try:
        result = run_demo(storage, args.model)
        print(f"FactoryPulse demo ready: {result['stats']}")
    finally:
        storage.close()


if __name__ == "__main__":
    main()
