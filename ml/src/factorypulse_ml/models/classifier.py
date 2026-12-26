from factorypulse.models import FailureClassifier, classification_metrics


class FailureModeClassifier(FailureClassifier):
    """Compatibility name for the failure-mode classifier."""


def train_classifier(rows):
    return FailureModeClassifier().fit(rows)


__all__ = ["FailureModeClassifier", "train_classifier", "classification_metrics"]
