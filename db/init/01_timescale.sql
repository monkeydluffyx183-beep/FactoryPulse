-- FactoryPulse canonical PostgreSQL / TimescaleDB schema
-- Safe to run on a fresh database; application repositories use the same names.
CREATE EXTENSION IF NOT EXISTS timescaledb;

CREATE TABLE IF NOT EXISTS machines (
    machine_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    asset_type TEXT NOT NULL DEFAULT 'turbofan',
    location TEXT NOT NULL DEFAULT 'plant-1',
    install_date DATE,
    status TEXT NOT NULL DEFAULT 'active',
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb
);

CREATE TABLE IF NOT EXISTS sensors (
    sensor_id TEXT PRIMARY KEY,
    machine_id TEXT NOT NULL REFERENCES machines(machine_id) ON DELETE CASCADE,
    sensor_type TEXT NOT NULL,
    unit TEXT,
    min_valid DOUBLE PRECISION,
    max_valid DOUBLE PRECISION,
    UNIQUE(machine_id, sensor_type)
);

CREATE TABLE IF NOT EXISTS telemetry (
    id BIGSERIAL,
    time TIMESTAMPTZ NOT NULL,
    machine_id TEXT NOT NULL,
    sensor TEXT NOT NULL,
    value DOUBLE PRECISION NOT NULL,
    quality INTEGER NOT NULL DEFAULT 100 CHECK (quality BETWEEN 0 AND 100)
);
SELECT create_hypertable('telemetry', 'time', if_not_exists => TRUE);
CREATE UNIQUE INDEX IF NOT EXISTS idx_telemetry_unique ON telemetry(machine_id, sensor, time);
CREATE INDEX IF NOT EXISTS idx_telemetry_machine_time ON telemetry(machine_id, time DESC);

CREATE TABLE IF NOT EXISTS feature_snapshots (
    time TIMESTAMPTZ NOT NULL,
    machine_id TEXT NOT NULL,
    features JSONB NOT NULL,
    PRIMARY KEY(machine_id, time)
);
SELECT create_hypertable('feature_snapshots', 'time', if_not_exists => TRUE);

CREATE TABLE IF NOT EXISTS predictions (
    id BIGSERIAL PRIMARY KEY,
    time TIMESTAMPTZ NOT NULL,
    machine_id TEXT NOT NULL,
    model_name TEXT NOT NULL,
    model_version TEXT NOT NULL,
    anomaly_score DOUBLE PRECISION,
    rul_hours DOUBLE PRECISION,
    failure_prob DOUBLE PRECISION,
    failure_mode TEXT,
    health_score DOUBLE PRECISION,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb
);
SELECT create_hypertable('predictions', 'time', if_not_exists => TRUE);
CREATE INDEX IF NOT EXISTS idx_predictions_machine_time ON predictions(machine_id, time DESC);

CREATE TABLE IF NOT EXISTS alerts (
    id BIGSERIAL PRIMARY KEY,
    time TIMESTAMPTZ NOT NULL,
    machine_id TEXT NOT NULL,
    severity TEXT NOT NULL CHECK (severity IN ('info', 'warning', 'critical')),
    alert_type TEXT NOT NULL,
    message TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'open',
    acknowledged BOOLEAN NOT NULL DEFAULT FALSE,
    acknowledged_by TEXT,
    acknowledged_at TIMESTAMPTZ,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb
);
SELECT create_hypertable('alerts', 'time', if_not_exists => TRUE);
CREATE INDEX IF NOT EXISTS idx_alerts_open ON alerts(machine_id, status);

CREATE TABLE IF NOT EXISTS work_orders (
    id BIGSERIAL PRIMARY KEY,
    alert_id BIGINT REFERENCES alerts(id),
    machine_id TEXT NOT NULL,
    title TEXT NOT NULL,
    diagnosis TEXT NOT NULL,
    recommended_action TEXT NOT NULL,
    priority TEXT NOT NULL DEFAULT 'medium',
    parts_needed JSONB NOT NULL DEFAULT '[]'::jsonb,
    citations JSONB NOT NULL DEFAULT '[]'::jsonb,
    status TEXT NOT NULL DEFAULT 'draft',
    created_by TEXT NOT NULL DEFAULT 'copilot',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS users (
    id BIGSERIAL PRIMARY KEY,
    username TEXT UNIQUE NOT NULL,
    password_hash TEXT NOT NULL,
    role TEXT NOT NULL,
    full_name TEXT
);

CREATE TABLE IF NOT EXISTS audit_log (
    id BIGSERIAL PRIMARY KEY,
    ts TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    user_id BIGINT,
    action TEXT NOT NULL,
    resource_type TEXT,
    resource_id TEXT,
    detail JSONB NOT NULL DEFAULT '{}'::jsonb
);

CREATE TABLE IF NOT EXISTS drift_reports (
    id BIGSERIAL PRIMARY KEY,
    ts TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    model_name TEXT,
    model_version TEXT,
    feature_name TEXT,
    metric_type TEXT NOT NULL,
    metric_value DOUBLE PRECISION NOT NULL,
    threshold DOUBLE PRECISION NOT NULL,
    is_drift BOOLEAN NOT NULL,
    detail JSONB NOT NULL DEFAULT '{}'::jsonb
);

CREATE TABLE IF NOT EXISTS dead_letter (
    id BIGSERIAL PRIMARY KEY,
    received_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    raw_payload JSONB NOT NULL,
    reason_code TEXT NOT NULL,
    reason_detail TEXT
);

-- Continuous aggregates retain dashboard-friendly rollups after raw retention.
CREATE MATERIALIZED VIEW IF NOT EXISTS telemetry_1min
WITH (timescaledb.continuous) AS
SELECT time_bucket('1 minute', time) AS bucket, machine_id, sensor,
       AVG(value) AS avg_value, MIN(value) AS min_value, MAX(value) AS max_value,
       STDDEV(value) AS std_value, COUNT(*) AS sample_count
FROM telemetry GROUP BY bucket, machine_id, sensor
WITH NO DATA;

CREATE MATERIALIZED VIEW IF NOT EXISTS telemetry_1hr
WITH (timescaledb.continuous) AS
SELECT time_bucket('1 hour', time) AS bucket, machine_id, sensor,
       AVG(value) AS avg_value, MIN(value) AS min_value, MAX(value) AS max_value,
       STDDEV(value) AS std_value, COUNT(*) AS sample_count
FROM telemetry GROUP BY bucket, machine_id, sensor
WITH NO DATA;

-- Policies are optional on older TimescaleDB versions.  The tables and
-- continuous aggregates above remain usable if a policy already exists.
DO $$
BEGIN
    PERFORM add_retention_policy('telemetry', INTERVAL '90 days', if_not_exists => TRUE);
EXCEPTION WHEN OTHERS THEN
    RAISE NOTICE 'telemetry retention policy skipped: %', SQLERRM;
END $$;
DO $$
BEGIN
    PERFORM add_continuous_aggregate_policy('telemetry_1min',
        start_offset => INTERVAL '3 hours', end_offset => INTERVAL '1 minute',
        schedule_interval => INTERVAL '1 minute', if_not_exists => TRUE);
EXCEPTION WHEN OTHERS THEN
    RAISE NOTICE 'telemetry_1min policy skipped: %', SQLERRM;
END $$;
DO $$
BEGIN
    PERFORM add_continuous_aggregate_policy('telemetry_1hr',
        start_offset => INTERVAL '2 days', end_offset => INTERVAL '1 hour',
        schedule_interval => INTERVAL '1 hour', if_not_exists => TRUE);
EXCEPTION WHEN OTHERS THEN
    RAISE NOTICE 'telemetry_1hr policy skipped: %', SQLERRM;
END $$;
