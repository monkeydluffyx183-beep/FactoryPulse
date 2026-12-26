from factorypulse.simulator import HTTPTransport, MQTTTransport, StorageTransport


def get_transport(config):
    kind = getattr(config, "transport_type", "storage").lower()
    if kind == "http":
        return HTTPTransport(getattr(config, "http_target_url", "http://ingestion:8000/api/v1/telemetry"))
    if kind == "mqtt":
        return MQTTTransport(config.mqtt_broker, config.mqtt_port, config.mqtt_topic)
    from factorypulse.storage import SQLiteStorage

    return StorageTransport(SQLiteStorage())


__all__ = ["HTTPTransport", "MQTTTransport", "StorageTransport", "get_transport"]
