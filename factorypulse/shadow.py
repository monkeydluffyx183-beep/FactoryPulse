"""Shadow model comparison without allowing staging output to trigger alerts."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any


@dataclass
class ShadowComparison:
    machine_id: str
    production: dict[str, Any]
    staging: dict[str, Any]
    agreement: bool
    differences: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "machine_id": self.machine_id,
            "production": self.production,
            "staging": self.staging,
            "agreement": self.agreement,
            "differences": self.differences,
        }


def compare_predictions(
    production: Mapping[str, Any],
    staging: Mapping[str, Any],
    machine_id: str | None = None,
    tolerance: float = 0.1,
) -> ShadowComparison:
    keys = ("anomaly_score", "rul_hours", "failure_prob", "health_score")
    differences: dict[str, float] = {}
    for key in keys:
        if production.get(key) is not None and staging.get(key) is not None:
            differences[key] = abs(float(production[key]) - float(staging[key]))
    agreement = all(value <= tolerance for value in differences.values()) and bool(differences)
    return ShadowComparison(
        machine_id=machine_id or str(production.get("machine_id", staging.get("machine_id", "unknown"))),
        production=dict(production),
        staging=dict(staging),
        agreement=agreement,
        differences=differences,
    )
