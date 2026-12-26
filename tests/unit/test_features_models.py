import json

import pytest

from factorypulse.domain import TelemetryReading
from factorypulse.features import (
    feature_snapshot,
    load_cmapss,
    rolling_features,
    spectral_stats,
    split_by_machine,
)
from factorypulse.models import AnomalyDetector, EnsembleModel, FailureClassifier, RULRegressor


def readings(count=12):
    from datetime import datetime, timedelta, timezone

    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    return [
        TelemetryReading(start + timedelta(minutes=30 * i), "M1", "vibration", 1 + i * 0.1)
        for i in range(count)
    ]


def test_rolling_features_are_causal_and_grouped():
    rows = rolling_features(readings(), windows=(3,))
    assert rows[-1]["roll_mean_3"] == pytest.approx(2.0)
    assert rows[2]["roll_mean_3"] == pytest.approx(1.1)
    assert rows[0]["roll_std_3"] == 0


def test_spectral_stats_and_snapshot_are_finite():
    stats = spectral_stats([1, 2, 1, 2, 1, 2])
    assert stats["spectral_energy"] > 0
    snapshot = feature_snapshot(readings())
    assert snapshot["machine_id"] == "M1"
    assert snapshot["sensor_vibration"] == pytest.approx(2.1)


def test_machine_split_never_leaks_a_machine():
    rows = [TelemetryReading(r.time, f"M{i % 5}", r.sensor, r.value) for i, r in enumerate(readings(20))]
    splits = split_by_machine(rows)
    machine_sets = [{r.machine_id for r in rows} for rows in splits.values()]
    assert machine_sets[0].isdisjoint(machine_sets[1])
    assert machine_sets[0].isdisjoint(machine_sets[2])
    assert machine_sets[1].isdisjoint(machine_sets[2])


def test_cmapss_loader_handles_missing_file(tmp_path):
    assert load_cmapss(tmp_path / "missing.txt") == []


def test_models_serialize_and_normal_prediction_is_not_failure_risk():
    rows = readings()
    anomaly = AnomalyDetector().fit(rows)
    assert anomaly.predict(rows[-1])["anomaly_score"] >= 0
    labelled = [
        dict(
            feature_snapshot(rows[: i + 1]),
            rul=float(100 - i),
            failure_mode="normal" if i < 8 else "bearing_wear",
        )
        for i in range(len(rows))
    ]
    rul = RULRegressor().fit(labelled)
    classifier = FailureClassifier().fit(labelled)
    normal = classifier.predict(labelled[0])
    assert normal["failure_prob"] < 0.5
    model = EnsembleModel(anomaly, rul, classifier).fit(rows, labelled)
    restored = EnsembleModel.from_dict(json.loads(json.dumps(model.to_dict())))
    prediction = restored.predict("M1", rows)
    assert prediction.machine_id == "M1"
    assert 0 <= prediction.health_score <= 100
