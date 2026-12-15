import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "ml"))


@pytest.fixture(scope="session")
def client(tmp_path_factory):
    """API client backed by a throwaway SQLite file."""
    os.environ["FETALGUARD_DB"] = str(tmp_path_factory.mktemp("db") / "test.db")
    from fastapi.testclient import TestClient

    from backend import database
    database.DB_PATH = Path(os.environ["FETALGUARD_DB"])
    from backend.main import app
    with TestClient(app) as c:
        yield c
