from factorypulse.models import AnomalyDetector


class IsolationForestModel(AnomalyDetector):
    """Compatibility name for the robust anomaly baseline."""


def train_isolation_forest(readings):
    return IsolationForestModel().fit(readings)
