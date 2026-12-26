# FactoryPulse

**Industrial equipment intelligence, consolidated and runnable.**

FactoryPulse ingests machine telemetry, builds causal features, estimates
anomalies / remaining useful life (RUL) / failure hypotheses, applies
hysteresis alerts, and turns evidence into citation-grounded maintenance work
orders. This workspace combines the four team repositories into one coherent
M1–M6 implementation rather than leaving six different partial scaffolds.

## What is included

| Milestone | Implemented capability |
| --- | --- |
| M1 — foundation | Canonical domain model, idempotent SQL schema, demo seed, Docker Compose, CI |
| M2 — data | JSON/JSONL/CSV/MQTT/HTTP simulation, validation, dead letters, deduplication, rolling/trend/spectral features |
| M3 — ML | Serializable anomaly, RUL, and failure-classifier baselines; machine-wise splits; evaluation and drift metrics |
| M4 — serving | FastAPI inference, persisted predictions, health scores, hysteresis alerts, acknowledgement, shadow comparison |
| M5 — copilot | Intent routing, evidence tools, local/Qdrant retrieval, citations, draft work orders, optional LangGraph adapter |
| M6 — console/ops | Zero-dependency web console, optional Streamlit adapter, drift reports, Prometheus metrics, MLflow hook, load-test example |

The default models are deliberately small, deterministic baselines. They make
the complete workflow testable without a GPU or external API key; they are not
represented as calibrated safety-critical models.

## Quick start — no Docker required

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -e '.[dev]'
make demo                 # seed, train, score, and print a fleet summary
make web                  # lightweight dashboard + console JSON routes on port 8000
# Or, instead of `make web`, serve the full FastAPI/OpenAPI API on port 8000:
make api
```

Open `http://localhost:8000` (or the preview URL supplied by your environment).
The web console uses relative browser requests and binds to `0.0.0.0`. The
console's compact routes are `/api/health`, `/api/stats`, `/api/machines`, and
`/api/copilot`; use `make api` for the complete `/api/v1` and `/docs` interface.

Useful commands:

```bash
make test                 # unit, API, integration, and compatibility tests
make lint
make seed                 # idempotent demo assets/users/history + model
make train                # train and evaluate a baseline artifact
python -m factorypulse.simulator --transport storage --periods 12
python scripts/download_datasets.py --dataset ai4i
```

`make demo` is the zero-configuration local demo. `make up` is the container
workflow described below.

## Container workflow

```bash
cp .env.example .env       # replace development secrets for any real deployment
docker compose up -d --build
```

Services and ports:

| Service | Port | Purpose |
| --- | ---: | --- |
| Console | 8501 | Web fleet/alert/copilot console |
| Ingestion | 8000 | HTTP telemetry API and optional MQTT consumer |
| Inference | 8001 | Features, predictions, alerts, shadow comparison |
| Copilot | 8002 | Grounded copilot and work orders |
| Alerting | 8003 | Alert service adapter |
| TimescaleDB | 5432 | PostgreSQL/TimescaleDB schema and persistent deployment option |
| Redis | 6379 | Online cache connector setting |
| Mosquitto | 1883 / 9001 | MQTT broker |
| Qdrant | 6333 / 6334 | Vector-store connector setting |
| MLflow | 5000 | Experiment/model registry service |

The default Compose demo shares a SQLite volume so every service works without
additional setup. To use TimescaleDB instead, run:

```bash
docker compose -f docker-compose.yml -f docker-compose.postgres.yml up -d --build
```

The override sets `DATABASE_URL`; the application selects `PostgresStorage`.
SQLite is intentionally the reliable demo default, not a claim that SQLite is
the production database.

## API tour

The full API is available under `/api/v1`; interactive OpenAPI docs are at
`/docs` on the FastAPI services.

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/health` | Storage and service health |
| GET | `/api/v1/machines` | Fleet with latest prediction and open-alert count |
| GET | `/api/v1/machines/{id}` | Sensors, latest readings, features, predictions, alerts |
| POST | `/api/v1/telemetry` | Validate, deduplicate, persist, and score a batch |
| GET | `/api/v1/telemetry` | Recent telemetry |
| POST | `/api/v1/features` | Create a feature snapshot |
| POST | `/api/v1/predict` | Score a machine from stored or supplied readings |
| GET | `/api/v1/predictions` | Prediction history |
| GET/POST | `/api/v1/alerts` | List alerts / acknowledge or close by ID |
| POST | `/api/v1/drift/check` | PSI + KS drift check and persisted report |
| POST | `/api/v1/copilot` | Grounded answer or draft work order |
| GET | `/api/v1/work-orders` | Draft work-order history |
| POST | `/api/v1/shadow/compare` | Compare production/staging predictions without alerting |
| GET | `/metrics` | Prometheus-compatible service gauges |

With `make api` running on port 8000 (or the ingestion service in Compose),
example telemetry payload:

```bash
curl -X POST http://localhost:8000/api/v1/telemetry \
  -H 'Content-Type: application/json' \
  -d '{"readings":[{"time":"2026-01-01T00:00:00Z","machine_id":"CNC-07","sensor":"temperature","value":82.5,"quality":100}]}'
```

Example copilot request:

```bash
curl -X POST http://localhost:8002/api/v1/copilot \
  -H 'Content-Type: application/json' \
  -d '{"machine_id":"BRG-04","message":"Why is BRG-04 vibrating?"}'
```

## Architecture in one view

```text
Simulator / dataset / MQTT
          |
          v
   Ingestion + validation + dead letter
          |
          v
   TimescaleDB (or local SQLite)
          |
          v
   Feature pipeline -> ensemble models -> predictions -> hysteresis alerts
          |                                  |
          v                                  v
   Drift / shadow evaluation          Grounded copilot -> work orders
          |                                  |
          +---------- Web console <----------+
```

See [docs/architecture.md](docs/architecture.md) for schemas and failure
handling, [docs/runbook.md](docs/runbook.md) for operations, and
[docs/provenance.md](docs/provenance.md) for how the four forks were reconciled.

## Data and model notes

- **C-MAPSS / IMS / AI4I** are supported by the loaders and dataset script, but
  large datasets are not committed to Git. NASA portal terms may require a
  manual download; the script says so explicitly.
- Demo labels and telemetry are synthetic. Replace them with labelled
  C-MAPSS/IMS/AI4I data before evaluating real-world performance.
- The default ensemble uses per-sensor robust anomaly scores, ridge RUL
  regression, and normalized nearest-centroid failure classification. The
  `factorypulse_ml` compatibility package exposes extension points for
  scikit-learn, autoencoders, and other production models.
- The copilot uses a built-in maintenance handbook and citations by default.
  It does not require an LLM key. Set `RAG_BACKEND=qdrant` and run
  `python scripts/index_documents.py --backend qdrant --url http://localhost:6333`
  to use the optional Qdrant vector store; deterministic hashed embeddings keep
  setup lightweight. `scripts/train.py --mlflow` opts into MLflow tracking, and
  `docker compose --profile observability up -d` starts Prometheus.
- SQLite is intended for development/tests. Use the PostgreSQL override,
  connection pooling, authentication, and backups for a real plant deployment.

## Project layout

```text
factorypulse/                 shared domain, storage, ML, APIs, console
services/<name>/src/          compatibility adapters for each original service
ml/src/factorypulse_ml/       data/feature/training/monitoring compatibility APIs
scripts/                      seed, train, demo, schema, dataset tools
db/init/ + scripts/init_db.sql canonical TimescaleDB schema
docs/                         architecture, ADRs, provenance, runbook
tests/                        unit, API, integration, load examples
```

## Source repositories consolidated

- [Preethis-23/Factory-Pulse](https://github.com/Preethis-23/Factory-Pulse) —
  service health/CI and initial TimescaleDB ideas.
- [varunsivasamy/factorypulse](https://github.com/varunsivasamy/factorypulse) —
  milestone layout, seed/data tooling, and service boundaries.
- [shrinithi19/FactoryPulse](https://github.com/shrinithi19/FactoryPulse) —
  demo assets, physical sensor ranges, and dataset guidance.
- [dhamodharan894/Factory-pulse](https://github.com/dhamodharan894/Factory-pulse) —
  canonical loaders, feature ideas, service schemas, and MLOps structure.

Empty stubs and incompatible schema variants were replaced by the shared
implementation; no fork is required at runtime.

## Development and security

Run `make test` and `make lint` before submitting changes. CI runs the same
checks plus Compose validation and a training smoke test. Demo users and the
local password hash are for exploration only; production authentication,
authorization, secret management, TLS, backups, and model calibration remain
deployment responsibilities.
