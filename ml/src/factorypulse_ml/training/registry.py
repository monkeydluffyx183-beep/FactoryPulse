"""Small local model registry; MLflow can be attached by deployment jobs."""

import json
from pathlib import Path


class ModelRegistry:
    def __init__(self, path="artifacts/registry.json"):
        self.path = Path(path)

    def register(self, name: str, version: str, artifact: str, metrics: dict | None = None):
        records = json.loads(self.path.read_text()) if self.path.exists() else []
        records.append(
            {
                "name": name,
                "version": version,
                "artifact": artifact,
                "metrics": metrics or {},
                "stage": "staging",
            }
        )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(records, indent=2))
        return records[-1]

    def list(self):
        return json.loads(self.path.read_text()) if self.path.exists() else []
