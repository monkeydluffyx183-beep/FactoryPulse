"""Command line entrypoint for FactoryPulse."""

from __future__ import annotations

import argparse

from .demo import run_demo
from .storage import SQLiteStorage


def main() -> None:
    parser = argparse.ArgumentParser(prog="factorypulse")
    sub = parser.add_subparsers(dest="command", required=True)
    demo = sub.add_parser("demo", help="seed, train, and score the demo fleet")
    demo.add_argument("--sqlite", default="factorypulse.db")
    demo.add_argument("--model", default="artifacts/models/ensemble.json")
    web = sub.add_parser("web", help="start the local web console")
    web.add_argument("--host", default="0.0.0.0")
    web.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    if args.command == "demo":
        storage = SQLiteStorage(args.sqlite)
        try:
            result = run_demo(storage, args.model)
            print(f"FactoryPulse demo ready: {result['stats']}")
        finally:
            storage.close()
    else:
        from .web import main as web_main

        web_main(["--host", args.host, "--port", str(args.port)])


if __name__ == "__main__":
    main()
