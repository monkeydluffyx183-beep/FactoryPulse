from factorypulse.models import RULRegressor, regression_metrics


class RULModel(RULRegressor):
    """Compatibility name for the serializable RUL regressor."""


def train_rul(rows):
    return RULModel().fit(rows)


__all__ = ["RULModel", "train_rul", "regression_metrics"]
