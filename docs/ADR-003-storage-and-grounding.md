# ADR-003: Development storage and grounded copilot

## Status

Accepted

## Context

The forks variously assumed local PostgreSQL, container hostnames, and an LLM
API key. A contributor should be able to run tests and the demo immediately.

## Decision

Use SQLite for local development and tests, with a canonical TimescaleDB schema
and PostgreSQL adapter for deployment. Use deterministic local retrieval and
citations for the default copilot. External Qdrant/MLflow/LLM services are
optional deployment integrations, not hidden demo dependencies.

## Consequences

- Zero-configuration setup and repeatable tests.
- Production still needs connection pooling, backups, authentication, and
  evaluated retrieval/model quality controls.
