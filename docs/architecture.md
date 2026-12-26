# FactoryPulse architecture

## Goals

FactoryPulse provides an inspectable path from raw sensor readings to a
maintenance decision. Every stage has a persistent representation so a demo,
test, or production deployment can be audited.

## Components

1. **Simulator / dataset replay** emits canonical `TelemetryReading` objects.
   It supports direct storage, HTTP, and MQTT transports and optional fault
   injection.
2. **Ingestion** normalizes fork-specific field aliases, checks finite values,
   physical ranges, quality, and duplicates. Invalid records go to
   `dead_letter`; valid records are batch persisted.
3. **Storage** uses SQLite for zero-config development and PostgreSQL for the
   TimescaleDB deployment. Canonical tables are `machines`, `sensors`,
   `telemetry`, `feature_snapshots`, `predictions`, `alerts`, `work_orders`,
   `users`, `audit_log`, `drift_reports`, and `dead_letter`.
4. **Features** are causal per machine/sensor: rolling mean/std/min/max/range,
   EWMA, rate of change, acceleration, slope, and optional spectral features.
   Offline and online callers share the same feature contract.
5. **Models** produce an anomaly score, RUL estimate, failure hypothesis, and
   bounded health score. Artifacts are JSON and can be loaded by any service.
6. **Alerting** opens at high thresholds and closes only after recovery.
   Active alerts are deduplicated per machine/type. Webhooks are best effort.
7. **Copilot** classifies intent, collects bounded evidence, retrieves manual
   passages, and emits citations. Work orders remain drafts until a person
   approves them.
8. **Console** exposes fleet health, alert queue, and copilot chat. The default
   implementation uses only Python's standard library; Streamlit is optional.

## Data contract

A reading has `time`, `machine_id`, `sensor`, `value`, and `quality` (0–100).
The API also accepts `timestamp`/`ts`, `asset_id`/`machine`, and
`sensor_id`/`sensor_type` aliases from the source repositories. Timestamps are
normalized to UTC. Unknown sensor names use a broad finite range; known
physical sensors have explicit ranges in `factorypulse/validation.py`.

## Failure handling

- Invalid readings are not silently dropped: they are returned as indexed
  errors and written to `dead_letter`.
- Duplicate `(machine_id, sensor, time)` records are counted, not duplicated.
- A model failure after a successful insert returns a warning and leaves the
  accepted telemetry intact.
- MQTT and webhook failures are logged without stopping the HTTP service.
- Shadow predictions are comparison data only and never trigger alerts.

## Deployment modes

| Mode | Storage | Use |
| --- | --- | --- |
| `make web` | local SQLite | laptop/demo/preview |
| `docker compose up` | shared SQLite volume | multi-service demo |
| Compose + Postgres override | TimescaleDB | persistent deployment |
| tests | in-memory SQLite | isolated/repeatable |

TimescaleDB hypertables, continuous aggregates, and retention policies are in
`scripts/init_db.sql` and `db/init/01_timescale.sql`.
