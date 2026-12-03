import pytest
from fastapi.testclient import TestClient

from src.api.main import app
from src.api.schemas import EXAMPLE


@pytest.fixture(scope="session")
def client():
    with TestClient(app) as c:
        yield c


@pytest.fixture
def hour():
    return dict(EXAMPLE)
