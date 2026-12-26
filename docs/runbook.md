# FactoryPulse runbook

## Local verification

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -e '.[dev,postgres,mqtt]'
make test
make lint
make demo
make web
```

Expected test result: all tests pass. The FastAPI test client may emit a
upstream deprecation warning; it does not affect the result.

## Container verification

```bash
cp .env.example .env
docker compose config --quiet
docker compose up -d --build
docker compose ps
docker compose logs --tail=100 ingestion inference copilot console
```

For TimescaleDB, add `-f docker-compose.postgres.yml` to both commands. Docker
is not required for the local demo.

## Common checks

```bash
curl http://localhost:8000/health
curl http://localhost:8000/api/v1/stats
curl http://localhost:8000/api/v1/machines
curl -X POST http://localhost:8000/api/v1/predict \
  -H 'Content-Type: application/json' -d '{"machine_id":"BRG-04"}'
curl -X POST http://localhost:8000/api/v1/copilot \
  -H 'Content-Type: application/json' \
  -d '{"machine_id":"BRG-04","message":"Draft a work order"}'
```

## Troubleshooting

- **No machines in console:** run `make seed` or start with demo mode enabled.
- **No model artifact:** the first prediction trains a demo artifact at
  `artifacts/models/ensemble.json`; set `MODEL_PATH` to override it.
- **MQTT not consuming:** install `paho-mqtt` and set `MQTT_ENABLED=true` on
  ingestion. The HTTP transport does not require this flag.
- **PostgreSQL driver missing:** install the `postgres` extra or
  `psycopg2-binary`.
- **Dataset download fails:** follow `python scripts/download_datasets.py`
  manual instructions; NASA/IMS portal terms cannot be bypassed.
- **Port already in use:** set `PORT` for the web console or change Compose
  port mappings.

## Operations and safety

Keep raw telemetry retention at 90 days unless a longer policy is explicitly
approved. Continuous aggregates are defined in the SQL init script. Back up
PostgreSQL and model artifacts together. Demo credentials are not production
credentials. A copilot work order is a draft, not authorization to perform
maintenance; technicians must inspect the asset and follow site safety
procedures.
