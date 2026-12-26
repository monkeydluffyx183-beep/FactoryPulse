import json
from pathlib import Path


def write_report(path, metrics: dict):
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(metrics, indent=2, sort_keys=True))
    return target
