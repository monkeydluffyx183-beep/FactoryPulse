"""Runtime wiring shared by the HTTP services and local demo."""

from __future__ import annotations

import os
from pathlib import Path

from .config import get_settings
from .demo import load_or_train_model, seed_demo
from .models import EnsembleModel
from .storage import SQLiteStorage

_storage: SQLiteStorage | None = None
_model: EnsembleModel | None = None
_model_storage: SQLiteStorage | None = None


def get_storage() -> SQLiteStorage:
    """Return a process-wide repository, selecting PostgreSQL when requested."""
    global _storage
    if _storage is not None:
        return _storage
    settings = get_settings()
    if settings.database_url:
        from .postgres import PostgresStorage

        _storage = PostgresStorage(settings.database_url)
    else:
        path = settings.sqlite_path
        if path != ":memory:":
            path = str(Path(path).expanduser())
        _storage = SQLiteStorage(path)
    return _storage


def get_model(storage: SQLiteStorage | None = None) -> EnsembleModel:
    global _model, _model_storage
    storage = storage or get_storage()
    if _model is None or _model_storage is not storage:
        path = os.environ.get("MODEL_PATH", "artifacts/models/ensemble.json")
        _model = load_or_train_model(storage, path)
        _model_storage = storage
    return _model


def reset_runtime() -> None:
    """Reset process caches (primarily useful for tests and CLI commands)."""
    global _storage, _model, _model_storage
    if _storage is not None:
        _storage.close()
    _storage = None
    _model = None
    _model_storage = None


def ensure_demo(storage: SQLiteStorage | None = None) -> SQLiteStorage:
    storage = storage or get_storage()
    if not storage.list_machines():
        seed_demo(storage, periods=48)
        # Build a model on the first request only when one is not already
        # available on disk.  This keeps health checks inexpensive.
        path = Path(os.environ.get("MODEL_PATH", "artifacts/models/ensemble.json"))
        if not path.exists():
            load_or_train_model(storage, path)
    return storage
