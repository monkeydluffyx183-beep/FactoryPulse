"""Ingestion service entrypoint (HTTP and optional MQTT)."""

import os

from .config import get_settings
from .mqtt_consumer import MQTTConsumer
from .service_apps import make_service_app

app = make_service_app("ingestion")
_consumer: MQTTConsumer | None = None


@app.on_event("startup")
def start_mqtt() -> None:
    global _consumer
    if os.environ.get("MQTT_ENABLED", "false").lower() not in {"1", "true", "yes", "on"}:
        return
    settings = get_settings()
    _consumer = MQTTConsumer(app.state.storage, settings.mqtt_broker, settings.mqtt_port, settings.mqtt_topic)
    _consumer.start()


@app.on_event("shutdown")
def stop_mqtt() -> None:
    global _consumer
    if _consumer is not None:
        _consumer.stop()
        _consumer = None


def main() -> None:
    import uvicorn

    settings = get_settings()
    uvicorn.run(app, host=settings.api_host, port=8000)


if __name__ == "__main__":
    main()
