"""Simulator configuration compatibility adapter."""

from factorypulse.config import Settings

SimulatorConfig = Settings
config = Settings.from_env()
