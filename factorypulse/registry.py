"""Optional MLflow tracking hook for training artifacts."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def track_training(
    model_path: str | Path, metrics: dict[str, Any], enabled: bool = False, tracking_uri: str | None = None
) -> dict[str, Any]:
    """Log a training run when explicitly enabled; otherwise return local status."""
    if not enabled:
        return {"backend": "local", "artifact": str(model_path)}
    try:
        import mlflow
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise RuntimeError("MLflow tracking requires the 'ml' extra or mlflow package") from exc
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
    flat_metrics = {}
    for key, value in metrics.items():
        if isinstance(value, (int, float)):
            flat_metrics[key] = float(value)
        elif isinstance(value, dict):
            for nested_key, nested_value in value.items():
                if isinstance(nested_value, (int, float)):
                    flat_metrics[f"{key}_{nested_key}"] = float(nested_value)
    with mlflow.start_run(run_name="factorypulse-training") as run:
        mlflow.log_artifact(str(model_path))
        if flat_metrics:
            mlflow.log_metrics(flat_metrics)
        mlflow.set_tag("project", "FactoryPulse")
        return {"backend": "mlflow", "run_id": run.info.run_id, "artifact": str(model_path)}
