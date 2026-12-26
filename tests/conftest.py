"""Test environment setup before any service module is imported."""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("SQLITE_PATH", ":memory:")
os.environ.setdefault("DEMO_MODE", "false")
os.environ.setdefault("MODEL_PATH", "/tmp/factorypulse-test-model.json")
for path in (str(ROOT), str(ROOT / "ml" / "src")):
    if path not in sys.path:
        sys.path.insert(0, path)
