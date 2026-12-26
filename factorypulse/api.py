"""FastAPI application exposing the complete FactoryPulse workflow."""

from __future__ import annotations

import os
from typing import Any

try:  # Keep the core package importable in minimal Python environments.
    from fastapi import FastAPI, HTTPException, Request
    from fastapi.responses import PlainTextResponse
except ImportError:  # pragma: no cover - exercised only without optional deps
    FastAPI = None  # type: ignore[assignment]
    HTTPException = None  # type: ignore[assignment]
    Request = None  # type: ignore[assignment]
    PlainTextResponse = None  # type: ignore[assignment]

from .alerts import HysteresisAlertEngine, process_prediction
from .copilot import Copilot
from .demo import seed_demo
from .domain import TelemetryReading, utc_now
from .drift import detect_drift
from .features import feature_snapshot
from .metrics import render_metrics
from .models import EnsembleModel
from .runtime import get_model, get_storage
from .shadow import compare_predictions
from .storage import SQLiteStorage
from .validation import validate_batch


def _error(status: int, detail: str) -> None:
    if HTTPException is None:
        raise RuntimeError(detail)
    raise HTTPException(status_code=status, detail=detail)


def create_app(
    storage: SQLiteStorage | None = None, model: EnsembleModel | None = None, demo: bool | None = None
) -> Any:
    if FastAPI is None:
        raise RuntimeError(
            "FastAPI is required for the HTTP API; install requirements.txt or use factorypulse.web"
        )
    settings_demo = os.environ.get("DEMO_MODE", "true").lower() in {"1", "true", "yes", "on"}
    demo = settings_demo if demo is None else demo
    storage = storage or get_storage()
    if demo and not storage.list_machines():
        seed_demo(storage, periods=48)
    app = FastAPI(
        title="FactoryPulse API",
        version="1.0.0",
        description="Telemetry ingestion, predictive maintenance, alerts, and grounded copilot",
    )
    app.state.storage = storage
    app.state.model = model
    app.state.alert_engine = HysteresisAlertEngine()
    app.state.copilot = Copilot.from_env(storage)

    def current_model() -> EnsembleModel:
        if app.state.model is None:
            app.state.model = get_model(storage)
        return app.state.model

    @app.get("/health")
    @app.get("/api/v1/health")
    def health() -> dict[str, Any]:
        result = storage.health()
        result.update(
            {"service": "factorypulse", "version": "1.0.0", "model_loaded": app.state.model is not None}
        )
        return result

    @app.get("/api/v1/stats")
    def stats() -> dict[str, Any]:
        return storage.stats()

    @app.get("/api/v1/machines")
    def machines() -> list[dict[str, Any]]:
        result = []
        for machine in storage.list_machines():
            item = machine.to_dict()
            predictions = storage.list_predictions(machine.machine_id, limit=1)
            item["latest_prediction"] = predictions[0].to_dict() if predictions else None
            item["open_alerts"] = len(storage.list_active_alerts(machine.machine_id))
            result.append(item)
        return result

    @app.get("/api/v1/machines/{machine_id}")
    def machine_detail(machine_id: str) -> dict[str, Any]:
        machine = storage.get_machine(machine_id)
        if machine is None:
            _error(404, f"machine {machine_id} not found")
        return {
            "machine": machine.to_dict(),
            "sensors": storage.list_sensors(machine_id),
            "latest_readings": [r.to_dict() for r in storage.latest_readings(machine_id)],
            "features": storage.latest_features(machine_id),
            "predictions": [p.to_dict() for p in storage.list_predictions(machine_id, limit=20)],
            "alerts": [a.to_dict() for a in storage.list_alerts(machine_id, limit=20)],
        }

    @app.post("/api/v1/telemetry")
    async def ingest(request: Request) -> dict[str, Any]:
        payload = await request.json()
        raw_readings = payload.get("readings", [payload] if "machine_id" in payload else [])
        if not raw_readings:
            _error(422, "readings must contain at least one reading")
        valid, issues = validate_batch(raw_readings)
        result = storage.insert_telemetry(valid)
        for issue in issues:
            storage.dead_letter(
                raw_readings[issue.index] if issue.index < len(raw_readings) else {},
                "validation",
                issue.reason,
            )
        # Make the feature/predict path immediately visible in the demo while
        # keeping ingestion useful with only the storage layer.
        prediction_result = None
        if valid:
            by_machine: dict[str, list[TelemetryReading]] = {}
            for reading in valid:
                by_machine.setdefault(reading.machine_id, []).append(reading)
            prediction_result = []
            for machine_id in by_machine:
                try:
                    history = storage.telemetry_history(machine_id, limit=1000)
                    features = feature_snapshot(history, machine_id=machine_id)
                    storage.save_features(utc_now(), machine_id, features)
                    prediction = current_model().predict(machine_id, history)
                    prediction_result.append(process_prediction(storage, prediction, app.state.alert_engine))
                except Exception as exc:
                    # A model error must not discard already accepted telemetry.
                    prediction_result.append({"machine_id": machine_id, "warning": str(exc)})
        return {
            "accepted": result["accepted"],
            "duplicates": result["duplicates"],
            "rejected": len(issues),
            "errors": [i.to_dict() for i in issues[:20]],
            "predictions": prediction_result,
        }

    @app.get("/api/v1/telemetry")
    def telemetry(machine_id: str | None = None, limit: int = 500) -> list[dict[str, Any]]:
        return storage.recent_telemetry(machine_id, limit)

    @app.post("/api/v1/features")
    async def features(request: Request) -> dict[str, Any]:
        payload = await request.json()
        readings = payload.get("readings", [])
        if not readings:
            _error(422, "readings are required")
        parsed = [TelemetryReading.from_dict(r) for r in readings]
        machine_id = payload.get("machine_id") or parsed[0].machine_id
        snapshot = feature_snapshot(parsed, machine_id=machine_id)
        storage.save_features(utc_now(), machine_id, snapshot)
        return snapshot

    @app.post("/api/v1/predict")
    async def predict(request: Request) -> dict[str, Any]:
        payload = await request.json()
        machine_id = payload.get("machine_id")
        if not machine_id:
            _error(422, "machine_id is required")
        if payload.get("readings"):
            readings = [TelemetryReading.from_dict(r) for r in payload["readings"]]
        else:
            readings = storage.telemetry_history(machine_id, limit=1000)
        if not readings:
            _error(404, f"no telemetry for {machine_id}")
        prediction = current_model().predict(machine_id, readings)
        storage.save_features(prediction.time, machine_id, prediction.metadata.get("features", {}))
        return process_prediction(storage, prediction, app.state.alert_engine)

    @app.get("/api/v1/predictions")
    def predictions(machine_id: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        return [p.to_dict() for p in storage.list_predictions(machine_id, limit=limit)]

    @app.get("/api/v1/alerts")
    def alerts(
        machine_id: str | None = None, status: str | None = None, limit: int = 100
    ) -> list[dict[str, Any]]:
        return [a.to_dict() for a in storage.list_alerts(machine_id, status=status, limit=limit)]

    @app.post("/api/v1/alerts/{alert_id}/acknowledge")
    async def acknowledge(alert_id: int, request: Request) -> dict[str, Any]:
        payload = await request.json() if await request.body() else {}
        alert = storage.acknowledge_alert(alert_id, payload.get("user", "operator"))
        if alert is None:
            _error(404, "alert not found")
        return alert.to_dict()

    @app.post("/api/v1/alerts/{alert_id}/close")
    def close_alert(alert_id: int) -> dict[str, Any]:
        alert = storage.close_alert(alert_id)
        if alert is None:
            _error(404, "alert not found")
        return alert.to_dict()

    @app.get("/api/v1/drift")
    def drift(limit: int = 100) -> list[dict[str, Any]]:
        return storage.list_drift(limit)

    @app.post("/api/v1/drift/check")
    async def drift_check(request: Request) -> dict[str, Any]:
        payload = await request.json()
        reference = [float(x) for x in payload.get("reference", [])]
        current = [float(x) for x in payload.get("current", [])]
        if not reference or not current:
            _error(422, "reference and current arrays are required")
        result = detect_drift(reference, current, float(payload.get("threshold", 0.25)))
        storage.record_drift(
            payload.get("model_name", "ensemble"),
            payload.get("model_version", "1.0.0"),
            payload.get("feature_name", "value"),
            "psi_ks",
            result["psi"],
            result["threshold"],
            result["is_drift"],
            result,
        )
        return result

    @app.post("/api/v1/copilot")
    async def copilot(request: Request) -> dict[str, Any]:
        payload = await request.json()
        message = payload.get("message", payload.get("query", "")).strip()
        if not message:
            _error(422, "message is required")
        return app.state.copilot.answer(
            message, payload.get("machine_id"), bool(payload.get("create_work_order", False))
        )

    @app.get("/api/v1/work-orders")
    def work_orders(machine_id: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        return [o.to_dict() for o in storage.list_work_orders(machine_id, limit=limit)]

    @app.post("/api/v1/shadow/compare")
    async def shadow_compare(request: Request) -> dict[str, Any]:
        payload = await request.json()
        production = payload.get("production")
        staging = payload.get("staging")
        if not isinstance(production, dict) or not isinstance(staging, dict):
            _error(422, "production and staging prediction objects are required")
        result = compare_predictions(
            production, staging, payload.get("machine_id"), float(payload.get("tolerance", 0.1))
        )
        # This endpoint only records a comparison.  It never feeds staging
        # output into the production alert engine.
        return result.to_dict()

    @app.get("/api/v1/models")
    def models() -> dict[str, Any]:
        model = current_model()
        return {
            "name": "ensemble",
            "version": model.version,
            "components": ["anomaly", "rul", "failure_classifier"],
            "artifact": os.environ.get("MODEL_PATH", "artifacts/models/ensemble.json"),
        }

    @app.get("/metrics")
    def metrics() -> Any:
        return PlainTextResponse(render_metrics(storage), media_type="text/plain; version=0.0.4")

    @app.get("/")
    def index() -> dict[str, Any]:
        return {"name": "FactoryPulse", "version": "1.0.0", "docs": "/docs", "health": "/health"}

    return app


# Importing the ASGI module must not seed or train a demo implicitly.  The
# independently deployable service apps opt into demo initialization.
app = create_app(demo=False) if FastAPI is not None else None
