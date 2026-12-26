from dataclasses import dataclass, field

from factorypulse.domain import TelemetryReading


@dataclass
class TelemetryBatch:
    readings: list[TelemetryReading] = field(default_factory=list)


__all__ = ["TelemetryReading", "TelemetryBatch"]
