"""Environment based configuration shared by all FactoryPulse services."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _bool(value: str | bool | None, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    """Runtime settings.

    Defaults are intentionally useful on a developer laptop.  Compose files
    override the host names with Docker service names and can select
    PostgreSQL by setting ``DATABASE_URL``.
    """

    database_url: str = ""
    sqlite_path: str = "factorypulse.db"
    db_host: str = "localhost"
    db_port: int = 5432
    db_name: str = "factorypulse"
    db_user: str = "factorypulse"
    db_password: str = "fp_dev_2024"
    redis_url: str = "redis://localhost:6379/0"
    mqtt_broker: str = "localhost"
    mqtt_port: int = 1883
    mqtt_topic: str = "factorypulse/telemetry"
    qdrant_url: str = "http://localhost:6333"
    mlflow_tracking_uri: str = "http://localhost:5000"
    llm_api_key: str = ""
    llm_model: str = "factorypulse-grounded-v1"
    llm_base_url: str = ""
    replay_speed: float = 2.0
    inject_faults: bool = True
    fault_probability: float = 0.04
    demo_mode: bool = True
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    secret_key: str = "factorypulse-local-development-only"

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> Settings:
        e = os.environ if env is None else env

        def get(*names: str, default: str = "") -> str:
            for name in names:
                if name in e:
                    return e[name]
            return default

        def integer(name: str, default: int) -> int:
            try:
                return int(get(name, default=str(default)))
            except ValueError:
                return default

        def floating(name: str, default: float) -> float:
            try:
                return float(get(name, default=str(default)))
            except ValueError:
                return default

        database_url = get("DATABASE_URL")
        if not database_url:
            # Keep the zero-configuration path SQLite.  Compose can opt into
            # PostgreSQL without changing application code.
            database_url = ""
        return cls(
            database_url=database_url,
            sqlite_path=get("SQLITE_PATH", "FACTORYPULSE_DB", default="factorypulse.db"),
            db_host=get("DB_HOST", default="localhost"),
            db_port=integer("DB_PORT", 5432),
            db_name=get("DB_NAME", "POSTGRES_DB", default="factorypulse"),
            db_user=get("DB_USER", "POSTGRES_USER", default="factorypulse"),
            db_password=get("DB_PASS", "DB_PASSWORD", "POSTGRES_PASSWORD", default="fp_dev_2024"),
            redis_url=get(
                "REDIS_URL",
                default=f"redis://{get('REDIS_HOST', default='localhost')}:{get('REDIS_PORT', default='6379')}/0",
            ),
            mqtt_broker=get("MQTT_BROKER", default="localhost"),
            mqtt_port=integer("MQTT_PORT", 1883),
            mqtt_topic=get("MQTT_TOPIC", default="factorypulse/telemetry"),
            qdrant_url=get(
                "QDRANT_URL",
                default=f"http://{get('QDRANT_HOST', default='localhost')}:{get('QDRANT_PORT', default='6333')}",
            ),
            mlflow_tracking_uri=get("MLFLOW_TRACKING_URI", default="http://localhost:5000"),
            llm_api_key=get("LLM_API_KEY"),
            llm_model=get("LLM_MODEL", default="factorypulse-grounded-v1"),
            llm_base_url=get("LLM_BASE_URL"),
            replay_speed=floating("REPLAY_SPEED", 2.0),
            inject_faults=_bool(get("INJECT_FAULTS", default="true"), True),
            fault_probability=floating("FAULT_PROBABILITY", 0.04),
            demo_mode=_bool(get("DEMO_MODE", default="true"), True),
            api_host=get("API_HOST", default="0.0.0.0"),
            api_port=integer("API_PORT", 8000),
            secret_key=get("SECRET_KEY", default="factorypulse-local-development-only"),
        )

    @property
    def postgres_url(self) -> str:
        if self.database_url:
            return self.database_url
        return f"postgresql://{self.db_user}:{self.db_password}@{self.db_host}:{self.db_port}/{self.db_name}"

    @property
    def data_dir(self) -> Path:
        return Path(os.environ.get("DATA_DIR", "data"))


def get_settings() -> Settings:
    return Settings.from_env()
