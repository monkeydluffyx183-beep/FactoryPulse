"""FactoryPulse: predictive maintenance for industrial equipment.

The package deliberately keeps the core domain independent of web and cloud
frameworks.  The FastAPI and Streamlit adapters live in separate modules so
the same pipeline can be used in tests, scripts, and production services.
"""

__version__ = "1.0.0"

from .domain import Alert, Machine, Prediction, TelemetryReading, WorkOrder

__all__ = [
    "__version__",
    "Alert",
    "Machine",
    "Prediction",
    "TelemetryReading",
    "WorkOrder",
]
