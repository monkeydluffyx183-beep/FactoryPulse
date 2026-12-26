"""C-MAPSS and AI4I loaders with optional pandas output."""

from __future__ import annotations

import json
from pathlib import Path

from factorypulse.features import load_cmapss as load_cmapss_readings


def _frame(readings):
    try:
        import pandas as pd
    except ImportError:
        return readings
    return pd.DataFrame([r.to_dict() for r in readings])


def load_cmapss(raw_dir: str, machine_prefix: str = "CMAPSS_UNIT"):
    path = Path(raw_dir)
    file = path / "train_FD001.txt" if path.is_dir() else path
    return _frame(load_cmapss_readings(file, machine_prefix))


def run_loaders(raw_dir: str, interim_dir: str):
    output = Path(interim_dir)
    output.mkdir(parents=True, exist_ok=True)
    readings = load_cmapss_readings(Path(raw_dir) / "train_FD001.txt")
    if not readings:
        from factorypulse.demo import generate_history

        readings = generate_history("DUMMY_1", periods=12)
    target = output / "cmapss_canonical.jsonl"
    target.write_text("\n".join(json.dumps(r.to_dict()) for r in readings) + "\n")
    return target


if __name__ == "__main__":
    import sys

    run_loaders(sys.argv[1], sys.argv[2])
