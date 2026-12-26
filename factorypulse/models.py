"""Lightweight, serializable baseline models for the FactoryPulse pipeline.

These models are intentionally dependency-free and deterministic.  They provide
working anomaly, RUL, and failure-mode baselines for development; the same
feature dictionaries can be consumed by scikit-learn, LightGBM, or a neural
network in a production training job.
"""

from __future__ import annotations

import json
import math
import statistics
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

from .domain import Prediction, TelemetryReading, utc_now
from .features import feature_snapshot


def _reading(item: TelemetryReading | Mapping) -> TelemetryReading:
    return item if isinstance(item, TelemetryReading) else TelemetryReading.from_dict(item)


def _numeric_features(row: Mapping[str, Any], exclude: set[str] | None = None) -> dict[str, float]:
    excluded = {
        "time",
        "timestamp",
        "ts",
        "machine_id",
        "sensor",
        "value",
        "quality",
        "rul",
        "label",
        "failure_mode",
        "failure_type",
    }
    excluded.update(exclude or set())
    result: dict[str, float] = {}
    for key, value in row.items():
        if key in excluded or isinstance(value, bool):
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(number):
            result[key] = number
    return result


def _sigmoid(value: float) -> float:
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-min(value, 700)))
    return math.exp(max(value, -700)) / (1.0 + math.exp(max(value, -700)))


def _solve(matrix: list[list[float]], vector: list[float]) -> list[float]:
    """Solve a small dense linear system with Gaussian elimination."""
    n = len(vector)
    augmented = [matrix[i][:] + [vector[i]] for i in range(n)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda row: abs(augmented[row][col]))
        if abs(augmented[pivot][col]) < 1e-12:
            augmented[col][col] += 1e-8
            pivot = col
        augmented[col], augmented[pivot] = augmented[pivot], augmented[col]
        divisor = augmented[col][col]
        if abs(divisor) < 1e-12:
            return [0.0] * n
        augmented[col] = [v / divisor for v in augmented[col]]
        for row in range(n):
            if row == col:
                continue
            factor = augmented[row][col]
            if factor:
                augmented[row] = [a - factor * b for a, b in zip(augmented[row], augmented[col], strict=True)]
    return [augmented[i][-1] for i in range(n)]


class AnomalyDetector:
    """Robust per-sensor baseline with an interpretable anomaly score."""

    def __init__(self, threshold: float = 0.75) -> None:
        self.threshold = threshold
        self.baselines: dict[str, dict[str, float]] = {}

    def fit(self, readings: Iterable[TelemetryReading | Mapping]) -> AnomalyDetector:
        groups: dict[str, list[float]] = defaultdict(list)
        for item in readings:
            reading = _reading(item)
            if math.isfinite(reading.value):
                groups[reading.sensor].append(reading.value)
        self.baselines = {}
        for sensor, values in groups.items():
            mean = statistics.fmean(values)
            std = statistics.pstdev(values) if len(values) > 1 else 0.0
            self.baselines[sensor] = {
                "mean": mean,
                "std": max(std, abs(mean) * 0.01, 1e-6),
                "min": min(values),
                "max": max(values),
                "count": len(values),
            }
        return self

    def score_value(self, value: float, sensor: str = "default") -> float:
        baseline = self.baselines.get(sensor)
        if not baseline:
            # A neutral score is safer than claiming an anomaly when the model
            # has not seen this sensor during training.
            return 0.0
        z = abs(value - baseline["mean"]) / baseline["std"]
        # Scores are bounded and monotonically increase with robust z-score.
        return max(0.0, min(1.0, z / 5.0))

    def predict(self, reading: TelemetryReading | Mapping) -> dict[str, float | bool]:
        reading = _reading(reading)
        score = self.score_value(reading.value, reading.sensor)
        return {"anomaly_score": score, "is_anomaly": score >= self.threshold}

    def to_dict(self) -> dict[str, Any]:
        return {"threshold": self.threshold, "baselines": self.baselines}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AnomalyDetector:
        model = cls(float(data.get("threshold", 0.75)))
        model.baselines = {
            str(k): {kk: float(vv) for kk, vv in v.items()} for k, v in data.get("baselines", {}).items()
        }
        return model


class RULRegressor:
    """Ridge linear regression over the shared numeric feature dictionary."""

    def __init__(self, ridge: float = 1.0) -> None:
        self.ridge = ridge
        self.feature_names: list[str] = []
        self.means: dict[str, float] = {}
        self.scales: dict[str, float] = {}
        self.coefficients: list[float] = []
        self.intercept: float = 0.0
        self.mean_target: float = 0.0

    def fit(self, rows: Iterable[Mapping[str, Any]]) -> RULRegressor:
        data = [dict(row) for row in rows if "rul" in row]
        if not data:
            self.mean_target = 0.0
            return self
        names = sorted({name for row in data for name in _numeric_features(row)})
        self.feature_names = names
        self.means = {name: statistics.fmean(float(row.get(name, 0.0)) for row in data) for name in names}
        self.scales = {}
        for name in names:
            values = [float(row.get(name, 0.0)) for row in data]
            self.scales[name] = max(statistics.pstdev(values) if len(values) > 1 else 0.0, 1e-6)
        targets = [max(0.0, float(row["rul"])) for row in data]
        self.mean_target = statistics.fmean(targets)
        if len(data) < 2 or not names:
            self.coefficients = []
            self.intercept = self.mean_target
            return self
        x = [
            [(float(row.get(name, 0.0)) - self.means[name]) / self.scales[name] for name in names]
            for row in data
        ]
        # Include an intercept as the final coefficient.
        x = [row + [1.0] for row in x]
        p = len(x[0])
        xtx = [[sum(row[i] * row[j] for row in x) for j in range(p)] for i in range(p)]
        xty = [sum(row[i] * target for row, target in zip(x, targets, strict=True)) for i in range(p)]
        for i in range(p - 1):
            xtx[i][i] += self.ridge
        coefficients = _solve(xtx, xty)
        self.coefficients = coefficients[:-1]
        self.intercept = coefficients[-1]
        return self

    def predict(self, row: Mapping[str, Any]) -> float:
        if not self.feature_names:
            return max(0.0, self.mean_target)
        values = []
        for name in self.feature_names:
            try:
                value = float(row.get(name, self.means.get(name, 0.0)))
            except (TypeError, ValueError):
                value = self.means.get(name, 0.0)
            values.append((value - self.means[name]) / self.scales[name])
        prediction = self.intercept + sum(c * v for c, v in zip(self.coefficients, values, strict=True))
        return max(0.0, prediction)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ridge": self.ridge,
            "feature_names": self.feature_names,
            "means": self.means,
            "scales": self.scales,
            "coefficients": self.coefficients,
            "intercept": self.intercept,
            "mean_target": self.mean_target,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RULRegressor:
        model = cls(float(data.get("ridge", 1.0)))
        model.feature_names = [str(x) for x in data.get("feature_names", [])]
        model.means = {str(k): float(v) for k, v in data.get("means", {}).items()}
        model.scales = {str(k): float(v) for k, v in data.get("scales", {}).items()}
        model.coefficients = [float(x) for x in data.get("coefficients", [])]
        model.intercept = float(data.get("intercept", 0.0))
        model.mean_target = float(data.get("mean_target", 0.0))
        return model


class FailureClassifier:
    """Nearest-centroid classifier with softmax probabilities."""

    def __init__(self) -> None:
        self.centroids: dict[str, dict[str, float]] = {}
        self.feature_names: list[str] = []
        self.scales: dict[str, float] = {}
        self.priors: dict[str, float] = {}

    def fit(self, rows: Iterable[Mapping[str, Any]]) -> FailureClassifier:
        labelled = [dict(row) for row in rows if row.get("failure_mode", row.get("label"))]
        if not labelled:
            return self
        self.feature_names = sorted({name for row in labelled for name in _numeric_features(row)})
        groups: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
        for row in labelled:
            groups[str(row.get("failure_mode", row.get("label")))].append(row)
        self.scales = {}
        for name in self.feature_names:
            values = [float(row.get(name, 0.0)) for row in labelled]
            self.scales[name] = max(statistics.pstdev(values) if len(values) > 1 else 0.0, 1e-6)
        self.centroids = {}
        for label, group in groups.items():
            self.centroids[label] = {
                name: statistics.fmean(float(row.get(name, 0.0)) for row in group)
                for name in self.feature_names
            }
        self.priors = {label: len(group) / len(labelled) for label, group in groups.items()}
        return self

    def predict(self, row: Mapping[str, Any]) -> dict[str, Any]:
        if not self.centroids:
            return {"failure_mode": "unknown", "failure_prob": 0.0, "probabilities": {"unknown": 1.0}}
        distances: dict[str, float] = {}
        for label, centroid in self.centroids.items():
            distance = 0.0
            for name in self.feature_names:
                try:
                    value = float(row.get(name, centroid[name]))
                except (TypeError, ValueError):
                    value = centroid[name]
                scale = self.scales.get(name, max(abs(centroid[name]), 1.0))
                distance += ((value - centroid[name]) / scale) ** 2
            distances[label] = distance / max(1, len(self.feature_names))
        # Convert distance to a probability distribution.  The prior keeps a
        # single-class model from producing overconfident predictions.
        logits = {
            label: -distance + 0.2 * math.log(max(self.priors.get(label, 0.01), 1e-9))
            for label, distance in distances.items()
        }
        maximum = max(logits.values())
        exponentials = {label: math.exp(max(-700, value - maximum)) for label, value in logits.items()}
        total = sum(exponentials.values()) or 1.0
        probabilities = {label: value / total for label, value in exponentials.items()}
        best = max(probabilities, key=probabilities.get)
        # ``failure_prob`` is risk, not merely confidence in the predicted
        # label.  A confident normal prediction must not create a failure
        # alert; a confident bearing_wear prediction must do so.
        failure_prob = (
            1.0 - probabilities.get("normal", 0.0) if "normal" in probabilities else probabilities[best]
        )
        return {"failure_mode": best, "failure_prob": failure_prob, "probabilities": probabilities}

    def to_dict(self) -> dict[str, Any]:
        return {
            "centroids": self.centroids,
            "feature_names": self.feature_names,
            "scales": self.scales,
            "priors": self.priors,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> FailureClassifier:
        model = cls()
        model.centroids = {
            str(k): {kk: float(vv) for kk, vv in v.items()} for k, v in data.get("centroids", {}).items()
        }
        model.feature_names = [str(x) for x in data.get("feature_names", [])]
        model.scales = {str(k): float(v) for k, v in data.get("scales", {}).items()}
        model.priors = {str(k): float(v) for k, v in data.get("priors", {}).items()}
        return model


class EnsembleModel:
    """Combine the three baseline models into one prediction payload."""

    def __init__(
        self,
        anomaly: AnomalyDetector | None = None,
        rul: RULRegressor | None = None,
        classifier: FailureClassifier | None = None,
        version: str = "1.0.0",
    ) -> None:
        self.anomaly = anomaly or AnomalyDetector()
        self.rul = rul or RULRegressor()
        self.classifier = classifier or FailureClassifier()
        self.version = version

    def fit(
        self,
        readings: Iterable[TelemetryReading | Mapping],
        labelled_rows: Iterable[Mapping[str, Any]] | None = None,
    ) -> EnsembleModel:
        items = [_reading(r) for r in readings]
        self.anomaly.fit(items)
        rows = list(labelled_rows or [])
        if not rows:
            rows = [dict(r.to_dict(), rul=0.0) for r in items]
        self.rul.fit(rows)
        self.classifier.fit(rows)
        return self

    def predict(
        self, machine_id: str, readings: Iterable[TelemetryReading | Mapping], time: datetime | None = None
    ) -> Prediction:
        items = [_reading(r) for r in readings]
        if not items:
            raise ValueError("cannot predict without telemetry")
        features = feature_snapshot(items, machine_id=machine_id, time=time)
        anomaly_scores = [self.anomaly.score_value(r.value, r.sensor) for r in items]
        anomaly_score = max(anomaly_scores, default=0.0)
        rul_hours = self.rul.predict(features)
        failure = self.classifier.predict(features)
        # Health is a transparent heuristic, not a claim of calibrated risk.
        rul_risk = 1.0 - min(max(rul_hours, 0.0) / 168.0, 1.0)
        health = max(
            0.0,
            min(
                100.0, 100.0 * (1.0 - 0.45 * anomaly_score - 0.35 * failure["failure_prob"] - 0.20 * rul_risk)
            ),
        )
        return Prediction(
            time=time or utc_now(),
            machine_id=machine_id,
            model_name="ensemble",
            model_version=self.version,
            anomaly_score=anomaly_score,
            rul_hours=rul_hours,
            failure_prob=failure["failure_prob"],
            failure_mode=failure["failure_mode"],
            health_score=health,
            metadata={"features": features, "probabilities": failure["probabilities"]},
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "anomaly": self.anomaly.to_dict(),
            "rul": self.rul.to_dict(),
            "classifier": self.classifier.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> EnsembleModel:
        return cls(
            anomaly=AnomalyDetector.from_dict(data.get("anomaly", {})),
            rul=RULRegressor.from_dict(data.get("rul", {})),
            classifier=FailureClassifier.from_dict(data.get("classifier", {})),
            version=str(data.get("version", "1.0.0")),
        )

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True))
        return path

    @classmethod
    def load(cls, path: str | Path) -> EnsembleModel:
        return cls.from_dict(json.loads(Path(path).read_text()))


def regression_metrics(actual: Sequence[float], predicted: Sequence[float]) -> dict[str, float]:
    if len(actual) != len(predicted) or not actual:
        raise ValueError("actual and predicted must have the same non-zero length")
    errors = [p - a for a, p in zip(actual, predicted, strict=True)]
    return {
        "mae": statistics.fmean(abs(e) for e in errors),
        "rmse": math.sqrt(statistics.fmean(e * e for e in errors)),
        # A floor of one avoids explosive percentages for near-zero RUL
        # labels while retaining a useful relative-error signal.
        "mape": statistics.fmean(abs(e) / max(abs(a), 1.0) for a, e in zip(actual, errors, strict=True)),
    }


def classification_metrics(actual: Sequence[str], predicted: Sequence[str]) -> dict[str, float]:
    if len(actual) != len(predicted) or not actual:
        raise ValueError("actual and predicted must have the same non-zero length")
    accuracy = sum(a == p for a, p in zip(actual, predicted, strict=True)) / len(actual)
    return {"accuracy": accuracy, "samples": len(actual)}
