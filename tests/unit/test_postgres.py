from factorypulse.postgres import PostgresStorage


def test_postgres_schema_uses_native_types():
    schema = PostgresStorage._postgres_schema()
    assert "time TIMESTAMPTZ" in schema
    assert "metadata JSONB" in schema
    assert "features JSONB" in schema
    assert "AUTOINCREMENT" not in schema


def test_sqlite_insert_dialect_is_translated():
    sql = """INSERT OR IGNORE INTO telemetry(time,machine_id,sensor,value,quality)
             VALUES(?,?,?,?,?)"""
    translated = PostgresStorage._translate(sql)
    assert "INSERT INTO telemetry" in translated
    assert "ON CONFLICT (machine_id,sensor,time) DO NOTHING" in translated
    assert "%s" in translated
    assert "?" not in translated
