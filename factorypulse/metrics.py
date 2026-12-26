"""Prometheus-compatible text metrics without a client dependency."""

from __future__ import annotations

from .storage import SQLiteStorage


def render_metrics(storage: SQLiteStorage) -> str:
    stats = storage.stats()
    lines = [
        "# HELP factorypulse_machines Registered machine count.",
        "# TYPE factorypulse_machines gauge",
        f"factorypulse_machines {stats['machines']}",
        "# HELP factorypulse_telemetry_stored Stored telemetry reading count.",
        "# TYPE factorypulse_telemetry_stored gauge",
        f"factorypulse_telemetry_stored {stats['telemetry']}",
        "# HELP factorypulse_alerts_open Unresolved alert count.",
        "# TYPE factorypulse_alerts_open gauge",
        f"factorypulse_alerts_open {stats['open_alerts']}",
        "# HELP factorypulse_predictions_stored Stored prediction count.",
        "# TYPE factorypulse_predictions_stored gauge",
        f"factorypulse_predictions_stored {stats['predictions']}",
    ]
    return "\n".join(lines) + "\n"
