"""Every test starts from the code's default settings, not the developer's backend/.env (keys, access code, voices)."""

import pytest

from app import places
from app.config import Settings, settings


@pytest.fixture(autouse=True)
def default_settings(monkeypatch):
    defaults = Settings(_env_file=None)
    for name in Settings.model_fields:
        monkeypatch.setattr(settings, name, getattr(defaults, name))


@pytest.fixture(autouse=True)
def no_cached_addresses():
    """places.address() remembers spots for the whole process: one test's fake map must not answer the next test."""
    places._addresses.clear()
    yield
    places._addresses.clear()
