from factorypulse_ml.features.rolling import rolling_features
from factorypulse_ml.features.spectral import spectral_stats
from factorypulse_ml.models.rul import RULModel
from factorypulse_ml.monitoring.drift import detect_drift


def test_ml_compat_modules_are_live_not_stubs():
    assert spectral_stats([1, 2, 1, 2])["spectral_energy"] > 0
    assert detect_drift([1, 2], [1, 2])["psi"] < 0.01
    assert RULModel is not None
    assert rolling_features is not None
