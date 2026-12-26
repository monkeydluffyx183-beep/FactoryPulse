from factorypulse.domain import TelemetryReading
from factorypulse.features import spectral_features as _spectral_features
from factorypulse.features import spectral_stats


def spectral_features(df, window: int = 50, group_cols=None):
    is_frame = hasattr(df, "columns") and hasattr(df, "to_dict")
    readings = [TelemetryReading.from_dict(r) for r in df.to_dict("records")] if is_frame else list(df)
    result = _spectral_features(readings, window=window)
    if is_frame:
        import pandas as pd

        return pd.DataFrame(result)
    return result


__all__ = ["spectral_features", "spectral_stats"]
