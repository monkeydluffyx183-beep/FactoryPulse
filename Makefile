PYTHON ?= python3
COMPOSE ?= docker compose

.PHONY: install demo web api up infra down seed train test test-unit test-api lint fmt clean clean-volume

install:
	$(PYTHON) -m pip install -e '.[dev,postgres,mqtt]'

# Zero-configuration, in-process demo (no Docker required).
demo:
	$(PYTHON) scripts/run_demo.py

# Live local console and JSON API on 0.0.0.0:8000.
web:
	$(PYTHON) -m factorypulse.web --host 0.0.0.0 --port 8000

# Full FastAPI/OpenAPI service; use instead of `make web` on this port.
api:
	$(PYTHON) -m uvicorn factorypulse.api:app --host 0.0.0.0 --port 8000

up:
	$(COMPOSE) up -d --build

infra:
	$(COMPOSE) up -d timescaledb redis mosquitto qdrant mlflow

down:
	$(COMPOSE) down

seed:
	$(PYTHON) scripts/seed_db.py --train

train:
	$(PYTHON) scripts/train.py --seed-demo

test:
	$(PYTHON) -m pytest

test-unit:
	$(PYTHON) -m pytest tests/unit

test-api:
	$(PYTHON) -m pytest tests/api

lint:
	$(PYTHON) -m ruff check factorypulse services ml scripts tests

fmt:
	$(PYTHON) -m ruff format factorypulse services ml scripts tests

clean:
	rm -f factorypulse.db factorypulse.db-wal factorypulse.db-shm
	find . -type d -name __pycache__ -prune -exec rm -rf {} +

clean-volume:
	$(COMPOSE) down -v
