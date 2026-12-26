# ADR-001: Interpretable anomaly and prediction ensemble

## Status

Accepted for the combined baseline implementation

## Context

The source repositories described an LSTM autoencoder + Isolation Forest
ensemble but contained empty model files. A runnable project needs a model
contract now, without hiding the difference between a baseline and a production
model.

## Decision

Use three serializable components behind one `EnsembleModel` interface:

- per-sensor robust baseline anomaly scores;
- ridge linear RUL regression over shared numeric features;
- normalized nearest-centroid failure classification.

The feature dictionary is shared by training and serving. Model artifacts are
JSON so staging and production can load the same contract. Scikit-learn,
autoencoders, and other models can be introduced behind the same interface.

## Consequences

- Low setup cost and deterministic tests; no GPU or external API required.
- Scores are baselines, not calibrated safety guarantees.
- Production deployments should evaluate labelled datasets and calibrate
  thresholds before using alerts for operational decisions.
