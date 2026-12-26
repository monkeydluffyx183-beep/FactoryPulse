"""Compatibility exports for the dataset replayer."""

from factorypulse.simulator import load_readings, replay


class Replayer:
    def __init__(
        self, data_dir="data/processed", transport=None, rate_hz=2.0, machine_count=-1, injector=None
    ):
        from pathlib import Path

        self.rate_hz = rate_hz
        self.transport = transport
        self.injector = injector
        self.readings = []
        for path in Path(data_dir).glob("*"):
            if path.suffix.lower() in {".json", ".jsonl", ".ndjson", ".csv"}:
                self.readings.extend(load_readings(path))
        if machine_count > 0:
            machines = sorted({r.machine_id for r in self.readings})[:machine_count]
            self.readings = [r for r in self.readings if r.machine_id in machines]

    def start(self):
        if not self.readings:
            from factorypulse.demo import generate_history

            self.readings = generate_history("CNC-07", periods=12)
        return replay(self.readings, self.transport, self.rate_hz, self.injector)


if __name__ == "__main__":
    from factorypulse.simulator import main

    main()
