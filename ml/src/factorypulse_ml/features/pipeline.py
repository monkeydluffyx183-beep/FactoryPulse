"""File-based feature pipeline compatible with the DVC fork."""

import json
from pathlib import Path

from factorypulse.domain import TelemetryReading
from factorypulse.features import feature_snapshot, rolling_features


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


def run_feature_pipeline(processed_dir: str, featured_dir: str):
    output = Path(featured_dir)
    output.mkdir(parents=True, exist_ok=True)
    written = []
    for path in Path(processed_dir).glob("*.jsonl"):
        readings = _read(path)
        if not readings:
            continue
        featured = rolling_features(readings)
        # Keep a model-ready snapshot alongside the long-form features.
        snapshots = [
            feature_snapshot([r for r in readings if r.machine_id == machine], machine_id=machine)
            for machine in sorted({r.machine_id for r in readings})
        ]
        target = output / f"{path.stem}_featured.jsonl"
        target.write_text("\n".join(json.dumps(r) for r in featured + snapshots) + "\n")
        written.append(target)
    return written


if __name__ == "__main__":
    import sys

    run_feature_pipeline(sys.argv[1], sys.argv[2])
