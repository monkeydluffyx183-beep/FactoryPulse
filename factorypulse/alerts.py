"""Alerting, health scoring, and webhook delivery."""

from __future__ import annotations

import json
import urllib.request
from dataclasses import dataclass
from typing import Any

from .domain import Alert, Prediction
from .storage import SQLiteStorage


def health_score(
    anomaly_score: float = 0.0,
    rul_hours: float | None = None,
    failure_prob: float = 0.0,
    active_alerts: int = 0,
) -> float:
    """Return a bounded 0–100 health score with explicit contribution weights."""
    anomaly = max(0.0, min(1.0, anomaly_score))
    failure = max(0.0, min(1.0, failure_prob))
    rul_risk = 0.0 if rul_hours is None else 1.0 - min(max(rul_hours, 0.0) / 168.0, 1.0)
    alert_risk = min(active_alerts, 3) / 3.0
    score = 100.0 * (1.0 - 0.40 * anomaly - 0.20 * rul_risk - 0.25 * failure - 0.15 * alert_risk)
    return round(max(0.0, min(100.0, score)), 2)


@dataclass
class AlertDecision:
    action: str
    alert: Alert | None = None


class HysteresisAlertEngine:
    """Open at high thresholds and close only after values recover.

    State is kept per machine and alert type.  This prevents alert flapping when
    a score hovers around a single threshold.
    """

    def __init__(
        self,
        anomaly_open: float = 0.75,
        anomaly_close: float = 0.35,
        rul_open_hours: float = 24.0,
        rul_close_hours: float = 72.0,
        failure_open: float = 0.70,
        failure_close: float = 0.30,
    ) -> None:
        self.anomaly_open = anomaly_open
        self.anomaly_close = anomaly_close
        self.rul_open_hours = rul_open_hours
        self.rul_close_hours = rul_close_hours
        self.failure_open = failure_open
        self.failure_close = failure_close
        self._active: dict[tuple[str, str], bool] = {}

    def _conditions(self, prediction: Prediction) -> list[tuple[str, float, float, float, str]]:
        conditions = [
            (
                "anomaly",
                prediction.anomaly_score or 0.0,
                self.anomaly_open,
                self.anomaly_close,
                "Anomaly score crossed the opening threshold",
            ),
        ]
        if prediction.rul_hours is not None:
            # RUL uses the inverse direction: low RUL opens, high RUL closes.
            conditions.append(
                (
                    "rul",
                    -prediction.rul_hours,
                    -self.rul_open_hours,
                    -self.rul_close_hours,
                    "Remaining useful life is low",
                )
            )
        conditions.append(
            (
                "failure",
                prediction.failure_prob or 0.0,
                self.failure_open,
                self.failure_close,
                "Failure probability crossed the opening threshold",
            )
        )
        return conditions

    def evaluate(self, prediction: Prediction) -> list[AlertDecision]:
        decisions: list[AlertDecision] = []
        for alert_type, value, open_at, close_at, message in self._conditions(prediction):
            key = (prediction.machine_id, alert_type)
            active = self._active.get(key, False)
            if not active and value >= open_at:
                self._active[key] = True
                if alert_type == "rul":
                    severity = "critical" if (prediction.rul_hours or 0) <= 6 else "warning"
                else:
                    severity = "critical" if value >= 0.9 else "warning"
                alert = Alert(
                    machine_id=prediction.machine_id,
                    severity=severity,
                    alert_type=alert_type,
                    message=f"{message} (value={value:.3f})",
                    time=prediction.time,
                    metadata={"prediction_id": prediction.model_name, "value": value},
                )
                decisions.append(AlertDecision("opened", alert))
            elif active and value < close_at:
                self._active[key] = False
                alert = Alert(
                    machine_id=prediction.machine_id,
                    severity="info",
                    alert_type=alert_type,
                    message=f"{alert_type} condition recovered",
                    time=prediction.time,
                    status="closed",
                    metadata={"value": value},
                )
                decisions.append(AlertDecision("closed", alert))
        return decisions

    def reset(self, machine_id: str | None = None) -> None:
        if machine_id is None:
            self._active.clear()
        else:
            for key in list(self._active):
                if key[0] == machine_id:
                    del self._active[key]

    def restore(self, storage: SQLiteStorage, machine_id: str) -> None:
        """Synchronize in-memory hysteresis state with persisted open alerts."""
        self.reset(machine_id)
        for alert in storage.list_active_alerts(machine_id):
            self._active[(alert.machine_id, alert.alert_type)] = True


class WebhookNotifier:
    """Best-effort JSON webhook notifier with a bounded timeout."""

    def __init__(self, url: str | None = None, timeout: float = 3.0) -> None:
        self.url = url
        self.timeout = timeout
        self.deliveries: list[dict[str, Any]] = []

    def send(self, alert: Alert) -> bool:
        if not self.url:
            return False
        payload = {"event": "alert", "alert": alert.to_dict()}
        request = urllib.request.Request(
            self.url,
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                success = 200 <= response.status < 300
        except Exception as exc:  # network failures must not stop ingestion
            self.deliveries.append({"alert_id": alert.id, "error": str(exc)})
            return False
        self.deliveries.append({"alert_id": alert.id, "status": response.status})
        return success


def process_prediction(
    storage: SQLiteStorage,
    prediction: Prediction,
    engine: HysteresisAlertEngine | None = None,
    notifier: WebhookNotifier | None = None,
) -> dict[str, Any]:
    """Persist a prediction and apply all alert state transitions."""
    engine = engine or HysteresisAlertEngine()
    engine.restore(storage, prediction.machine_id)
    prediction_id = storage.save_prediction(prediction)
    decisions = engine.evaluate(prediction)
    events: list[dict[str, Any]] = []
    for decision in decisions:
        alert = decision.alert
        if alert is None:
            continue
        if decision.action == "opened":
            alert_id, created = storage.create_alert(alert)
            alert.id = alert_id
            if created and notifier:
                notifier.send(alert)
            events.append({"action": "opened", "alert": alert.to_dict(), "created": created})
        elif decision.action == "closed":
            open_alerts = storage.list_active_alerts(prediction.machine_id)
            matching = [a for a in open_alerts if a.alert_type == alert.alert_type]
            for open_alert in matching:
                storage.close_alert(open_alert.id or 0)
            events.append({"action": "closed", "alert_type": alert.alert_type})
    return {"prediction_id": prediction_id, "prediction": prediction.to_dict(), "events": events}
