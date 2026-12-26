"""Canonical schema helpers (compatibility with the data-loader fork)."""

from factorypulse.domain import TelemetryReading


class TelemetryBatch:
    def __init__(self, readings):
        self.readings = list(readings)


def validate_dataframe(df):
    required = ["time", "machine_id", "sensor", "value", "quality"]
    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in dataframe: {missing}")
    result = df[required].copy()
    result["time"] = result["time"].astype("datetime64[ns, UTC]")
    result["machine_id"] = result["machine_id"].astype(str)
    result["sensor"] = result["sensor"].astype(str)
    result["value"] = result["value"].astype(float)
    result["quality"] = result["quality"].astype(int)
    return result


__all__ = ["TelemetryReading", "TelemetryBatch", "validate_dataframe"]
