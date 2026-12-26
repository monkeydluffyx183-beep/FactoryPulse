"""Optional MQTT consumer for the ingestion service."""

from __future__ import annotations

import json
import logging
from typing import Any

from .storage import SQLiteStorage
from .validation import validate_batch

logger = logging.getLogger(__name__)


class MQTTConsumer:
    def __init__(
        self,
        storage: SQLiteStorage,
        broker: str = "localhost",
        port: int = 1883,
        topic: str = "factorypulse/telemetry",
    ) -> None:
        self.storage = storage
        self.broker, self.port, self.topic = broker, port, topic
        self.client = None

    def start(self) -> None:
        try:
            import paho.mqtt.client as mqtt
        except ImportError:
            logger.warning("MQTT support is disabled because paho-mqtt is not installed")
            return
        self.client = mqtt.Client(protocol=mqtt.MQTTv311)
        self.client.on_connect = self._on_connect
        self.client.on_message = self._on_message
        self.client.connect(self.broker, self.port, keepalive=60)
        self.client.loop_start()

    def stop(self) -> None:
        if self.client:
            self.client.loop_stop()
            self.client.disconnect()

    def _on_connect(self, client: Any, userdata: Any, flags: Any, rc: int) -> None:
        if rc == 0:
            client.subscribe(self.topic)
        else:
            logger.error("MQTT connection failed with code %s", rc)

    def _on_message(self, client: Any, userdata: Any, message: Any) -> None:
        try:
            payload = json.loads(message.payload)
            raw = payload.get("readings", [])
            valid, issues = validate_batch(raw)
            for issue in issues:
                self.storage.dead_letter(
                    raw[issue.index] if issue.index < len(raw) else {}, "validation", issue.reason
                )
            self.storage.insert_telemetry(valid)
        except Exception:
            logger.exception("Could not process MQTT telemetry message")
