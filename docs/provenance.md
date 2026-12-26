# Consolidation provenance

This branch combines these public repositories supplied with the request:

| Repository | Useful contributions | Reconciliation |
| --- | --- | --- |
| Preethis-23/Factory-Pulse | Six service health stubs, CI shape, initial TimescaleDB schema | Replaced stubs with real shared services; retained CI and schema ideas |
| varunsivasamy/factorypulse | M1–M6 roadmap, seed/demo tooling, service boundaries | Kept milestone structure and expanded every boundary |
| shrinithi19/FactoryPulse | Six named demo machines, sensor ranges, cautious dataset download guidance | Merged asset catalog and physical validation; made downloads explicit/safe |
| dhamodharan894/Factory-pulse | Canonical C-MAPSS loader, rolling/spectral/trend ideas, service schemas, MLOps layout | Adapted useful logic into dependency-free shared core and compatibility package |

## Conflict resolution

- The forks used `assets`/`machines`, `sensor`/`sensor_id`, `time`/`ts`, and
  different quality conventions. The combined API accepts aliases but stores
  one canonical schema.
- The forks contained many zero-byte Python files and a malformed inference
  Dockerfile filename. Those artifacts were removed or replaced, not copied.
- The original ADR named an LSTM + Isolation Forest ensemble while the files
  were empty. The combined implementation ships honest lightweight baselines
  and exposes model extension points instead of claiming unimplemented models.
- SQLite is the development default because it needs no external processes.
  TimescaleDB remains the canonical persistent schema and Compose override.

No remote repository is needed to build or test this workspace.
