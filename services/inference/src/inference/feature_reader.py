from factorypulse.features import feature_snapshot


class FeatureReader:
    def __init__(self, storage):
        self.storage = storage

    def read(self, machine_id: str, include_rolling: bool = False) -> dict:
        history = self.storage.telemetry_history(machine_id, limit=1000)
        if not history:
            raise ValueError(f"no telemetry for {machine_id}")
        return feature_snapshot(history, machine_id=machine_id, include_rolling=include_rolling)
