"""Every test starts from the code's default settings, not the developer's backend/.env (keys, access code, voices)."""

import pytest

from app.config import Settings, settings


@pytest.fixture(autouse=True)
def default_settings(monkeypatch):
    defaults = Settings(_env_file=None)
    for name in Settings.model_fields:
        monkeypatch.setattr(settings, name, getattr(defaults, name))
