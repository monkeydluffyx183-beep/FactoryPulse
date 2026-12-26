"""Leakage-safe machine-wise dataset splits."""

import json
from pathlib import Path

from factorypulse.domain import TelemetryReading
from factorypulse.features import split_by_machine


def _read(path: Path):
    if path.suffix == ".jsonl":
        return [
            TelemetryReading.from_dict(json.loads(line))
            for line in path.read_text().splitlines()
            if line.strip()
        ]
    if path.suffix == ".parquet":
        import pandas as pd

        return [TelemetryReading.from_dict(r) for r in pd.read_parquet(path).to_dict("records")]
    return []


def split_data(interim_dir: str, processed_dir: str, train_ratio: float = 0.7, val_ratio: float = 0.15):
    output = Path(processed_dir)
    output.mkdir(parents=True, exist_ok=True)
    written = []
    for path in Path(interim_dir).glob("*.jsonl"):
        readings = _read(path)
        splits = split_by_machine(readings, train_ratio, val_ratio)
        for name, rows in splits.items():
            target = output / f"{path.stem.replace('_canonical', '')}_{name}.jsonl"
            target.write_text("\n".join(json.dumps(r.to_dict()) for r in rows) + ("\n" if rows else ""))
            written.append(target)
    return written


if __name__ == "__main__":
    import sys

    split_data(sys.argv[1], sys.argv[2])
