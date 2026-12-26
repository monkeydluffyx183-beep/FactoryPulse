"""Rolling feature compatibility wrapper."""

from factorypulse.domain import TelemetryReading
from factorypulse.features import rolling_features as _rolling_features


def rolling_features(df, windows=None, group_cols=None):
    is_frame = hasattr(df, "columns") and hasattr(df, "to_dict")
    readings = [TelemetryReading.from_dict(r) for r in df.to_dict("records")] if is_frame else list(df)
    result = _rolling_features(
        readings, windows=windows or (5, 10, 20, 50), group_cols=group_cols or ("machine_id", "sensor")
    )
    if is_frame:
        import pandas as pd

        return pd.DataFrame(result)
    return result
