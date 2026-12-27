"""
conftest.py — DeepGuard Test Configuration
==========================================

Forces ALL tests to use SQLite in-memory instead of Supabase PostgreSQL.
Works by overriding os.environ and Config at conftest import time — before
any test module or app code can read SUPABASE_DB_URL.

This covers ALL code paths:
  - create_app() calls in test fixtures
  - Route handlers that open their own DB sessions (auth, google oauth, etc.)
  - Any lazy imports of config.Config

No individual test file needs to be changed.
"""

import os

# ---------------------------------------------------------------------------
# Step 1: Override env vars BEFORE config.py is imported by anything else.
#         Config reads SUPABASE_DB_URL at class-definition time, so clearing
#         it here makes Config fall through to the SQLite override below.
# ---------------------------------------------------------------------------
os.environ.pop("SUPABASE_DB_URL", None)
os.environ.pop("DATABASE_URL", None)
os.environ["USE_MYSQL"] = "0"

# ---------------------------------------------------------------------------
# Step 2: Now import config and PATCH the class attribute directly so even
#         already-imported references get SQLite.
# ---------------------------------------------------------------------------
from config import Config  # noqa: E402  (must be after env override)
from sqlalchemy.pool import StaticPool  # noqa: E402

Config.SQLALCHEMY_DATABASE_URI = "sqlite:///:memory:"
Config.SQLALCHEMY_ENGINE_OPTIONS = {
    "connect_args": {"check_same_thread": False},
    "poolclass": StaticPool,
}
Config.SQLALCHEMY_TRACK_MODIFICATIONS = False
Config.TESTING = True

# ---------------------------------------------------------------------------
# Step 3: Wrap create_app so every call gets TESTING + SQLite enforced,
#         and tables are created in the fresh in-memory DB.
# ---------------------------------------------------------------------------
import pytest  # noqa: E402
from app import create_app as _original_create_app  # noqa: E402
from models.models import db as _db  # noqa: E402

_SQLITE_CFG = {
    "TESTING": True,
    "WTF_CSRF_ENABLED": False,
    "SQLALCHEMY_DATABASE_URI": "sqlite:///:memory:",
    "SQLALCHEMY_TRACK_MODIFICATIONS": False,
    "SQLALCHEMY_ENGINE_OPTIONS": {
        "connect_args": {"check_same_thread": False},
        "poolclass": StaticPool,
    },
}


def _make_app(extra=None):
    cfg = {**_SQLITE_CFG, **(extra or {})}
    cfg["SQLALCHEMY_DATABASE_URI"] = "sqlite:///:memory:"  # always enforce
    cfg["SQLALCHEMY_ENGINE_OPTIONS"] = {"connect_args": {"check_same_thread": False}}
    app = _original_create_app(cfg)
    with app.app_context():
        _db.create_all()
    return app


@pytest.fixture(autouse=True)
def _patch_create_app(monkeypatch):
    """Replace create_app in every already-imported test module with the
    SQLite-enforced version. autouse=True means this runs for every test."""
    import sys
    import app as _app_module

    monkeypatch.setattr(_app_module, "create_app", _make_app)

    # Patch local bindings in test modules (from app import create_app)
    for _mod in list(sys.modules.values()):
        if _mod and hasattr(_mod, "create_app") and _mod is not _app_module:
            try:
                monkeypatch.setattr(_mod, "create_app", _make_app)
            except (AttributeError, TypeError):
                pass

