"""Optional PostgreSQL/TimescaleDB adapter.

The adapter reuses the repository's portable queries and translates the small
SQLite dialect differences at the connection boundary.  It is deliberately
optional: local development does not need psycopg2 or a running database.
"""

from __future__ import annotations

import re
import threading
from collections.abc import Iterable, Sequence
from typing import Any

from .domain import TelemetryReading, isoformat
from .storage import SCHEMA, SQLiteStorage


class _Cursor:
    def __init__(self, cursor: Any, lastrowid: int | None = None) -> None:
        self._cursor = cursor
        self.lastrowid = lastrowid
        self.rowcount = cursor.rowcount

    def __getattr__(self, name: str) -> Any:
        return getattr(self._cursor, name)


class PostgresStorage(SQLiteStorage):
    """SQLite-compatible repository interface backed by PostgreSQL."""

    def __init__(self, database_url: str) -> None:
        try:
            import psycopg2
            from psycopg2.extras import RealDictCursor
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise RuntimeError("PostgreSQL storage requires psycopg2-binary") from exc
        self.path = database_url
        self._lock = threading.RLock()
        self._conn = psycopg2.connect(database_url, cursor_factory=RealDictCursor)
        self._conn.autocommit = True
        with self._conn.cursor() as cursor:
            cursor.execute(self._postgres_schema())

    @staticmethod
    def _postgres_schema() -> str:
        schema = SCHEMA.replace("INTEGER PRIMARY KEY AUTOINCREMENT", "SERIAL PRIMARY KEY")
        schema = schema.replace("INTEGER PRIMARY KEY", "SERIAL PRIMARY KEY")
        # Use native types rather than relying on lexical ISO ordering or
        # implicit text-to-JSON casts.  psycopg2 adapts the ISO strings and
        # JSON strings passed by the portable repository methods.
        for column in ("time", "ts", "created_at", "received_at", "acknowledged_at"):
            schema = re.sub(rf"\b{column} TEXT\b", f"{column} TIMESTAMPTZ", schema)
        schema = re.sub(r"\binstall_date TEXT\b", "install_date DATE", schema)
        schema = re.sub(r"\bmetadata TEXT\b", "metadata JSONB", schema)
        schema = re.sub(r"\bfeatures TEXT\b", "features JSONB", schema)
        schema = re.sub(r"\bparts_needed TEXT\b", "parts_needed JSONB", schema)
        schema = re.sub(r"\bcitations TEXT\b", "citations JSONB", schema)
        schema = re.sub(r"\bdetail TEXT\b", "detail JSONB", schema)
        schema = re.sub(r"\braw_payload TEXT\b", "raw_payload JSONB", schema)
        schema = schema.replace("'{}'", "'{}'::jsonb").replace("'[]'", "'[]'::jsonb")
        schema = re.sub(r"\bREAL\b", "DOUBLE PRECISION", schema)
        return schema

    @staticmethod
    def _translate(sql: str, returning_id: bool = False) -> str:
        sql = sql.replace("?", "%s")
        if sql.lstrip().upper().startswith("INSERT OR IGNORE INTO TELEMETRY"):
            sql = re.sub(r"INSERT OR IGNORE INTO", "INSERT INTO", sql, flags=re.I)
            sql += " ON CONFLICT (machine_id,sensor,time) DO NOTHING"
        if returning_id and re.match(r"\s*INSERT\s+INTO", sql, re.I) and " RETURNING " not in sql.upper():
            match = re.match(r"(\s*INSERT\s+INTO\s+(\w+))", sql, re.I)
            if match and match.group(2).lower() in {
                "telemetry",
                "predictions",
                "alerts",
                "work_orders",
                "dead_letter",
                "drift_reports",
                "audit_log",
            }:
                sql += " RETURNING id"
        return sql

    def _execute(self, sql: str, params: Sequence[Any] = ()) -> _Cursor:
        returning_id = bool(re.match(r"\s*INSERT\s+INTO", sql, re.I))
        translated = self._translate(sql, returning_id=returning_id)
        with self._lock, self._conn.cursor() as cursor:
            cursor.execute(translated, tuple(params))
            lastrowid = None
            if returning_id and " RETURNING id" in translated.upper():
                row = cursor.fetchone()
                if row:
                    lastrowid = row.get("id") if hasattr(row, "get") else row[0]
            return _Cursor(cursor, lastrowid)

    def _fetchall(self, sql: str, params: Sequence[Any] = ()) -> list[Any]:
        with self._lock, self._conn.cursor() as cursor:
            cursor.execute(self._translate(sql), tuple(params))
            return list(cursor.fetchall())

    def _fetchone(self, sql: str, params: Sequence[Any] = ()) -> Any:
        with self._lock, self._conn.cursor() as cursor:
            cursor.execute(self._translate(sql), tuple(params))
            return cursor.fetchone()

    def insert_telemetry(self, readings: Iterable[TelemetryReading]) -> dict[str, int]:
        accepted = duplicates = 0
        for reading in readings:
            result = self._execute(
                """INSERT OR IGNORE INTO telemetry(time,machine_id,sensor,value,quality)
                   VALUES(?,?,?,?,?)""",
                (isoformat(reading.time), reading.machine_id, reading.sensor, reading.value, reading.quality),
            )
            if result.rowcount:
                accepted += 1
            else:
                duplicates += 1
        return {"accepted": accepted, "duplicates": duplicates}

    def health(self) -> dict[str, Any]:
        try:
            self._fetchone("SELECT 1 AS ok")
            return {"status": "ok", "storage": "postgresql", "database_connected": True}
        except Exception as exc:  # pragma: no cover
            return {
                "status": "degraded",
                "storage": "postgresql",
                "database_connected": False,
                "error": str(exc),
            }


def create_postgres_storage(database_url: str) -> PostgresStorage:
    return PostgresStorage(database_url)
