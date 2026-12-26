# ADR-002: Shadow deployment for model evaluation

## Status

Accepted

## Context

Promoting a new model can change alerts and maintenance recommendations.

## Decision

Production predictions drive alerts. Staging predictions may be supplied to
`/api/v1/shadow/compare`, which records score differences and agreement without
calling the production alert engine. Promotion requires a labelled evaluation
and an explicit operational decision.

## Consequences

- Shadow output cannot accidentally trigger a work order or alert.
- Teams need to persist and review comparison results during a shadow period.
- The comparison endpoint is intentionally separate from model promotion.
