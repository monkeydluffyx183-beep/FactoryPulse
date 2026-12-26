"""Factory function for the independently deployable HTTP services."""

from __future__ import annotations

from .api import create_app


def make_service_app(service: str):
    app = create_app(demo=True)
    app.title = f"FactoryPulse {service.title()}"
    app.state.service = service
    return app
