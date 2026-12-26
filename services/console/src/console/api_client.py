"""Optional HTTP client for a separately deployed inference service."""

import json
import os
import urllib.request


class APIClient:
    def __init__(self, base_url: str | None = None):
        self.base_url = (base_url or os.environ.get("FACTORYPULSE_API_URL", "")).rstrip("/")

    def get(self, path: str):
        if not self.base_url:
            raise RuntimeError("Set FACTORYPULSE_API_URL to use the HTTP console client")
        with urllib.request.urlopen(self.base_url + path, timeout=10) as response:
            return json.loads(response.read())
