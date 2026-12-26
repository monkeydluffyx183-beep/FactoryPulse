"""Small async-compatible batch writer used by service adapters."""

from factorypulse.storage import SQLiteStorage
from factorypulse.validation import validate_batch


class BatchWriter:
    def __init__(self, storage=None):
        self.storage = storage or SQLiteStorage()
        self._pool = True
        self._buffer = []

    async def start(self):
        self._pool = True

    async def enqueue(self, readings):
        valid, issues = validate_batch(readings)
        for issue in issues:
            self.storage.dead_letter(
                issue.reading.to_dict() if issue.reading else {}, "validation", issue.reason
            )
        return self.storage.insert_telemetry(valid)

    async def _flush(self):
        return {"accepted": 0, "duplicates": 0}

    async def stop(self):
        self._pool = False
        self.storage.close()
