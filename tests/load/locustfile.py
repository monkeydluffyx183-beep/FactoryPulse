"""Optional load smoke test: ``locust -f tests/load/locustfile.py``."""

import os

from locust import HttpUser, between, task


class FactoryPulseUser(HttpUser):
    wait_time = between(1, 3)
    host = os.environ.get("LOAD_TEST_HOST", "http://localhost:8000")

    @task
    def health(self):
        self.client.get("/health")

    @task(2)
    def fleet(self):
        self.client.get("/api/v1/machines")
