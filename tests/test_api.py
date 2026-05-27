"""Tests for API module."""

import pytest
from fastapi.testclient import TestClient

from cortex.api.server import create_app
from cortex.core.config import CortexConfig


@pytest.fixture
def client():
    """Create test client."""
    config = CortexConfig()
    app = create_app(config)
    return TestClient(app)


class TestHealthEndpoint:
    """Tests for health endpoint."""

    def test_health_returns_200(self, client):
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json()["status"] == "healthy"


class TestRootEndpoint:
    """Tests for root endpoint."""

    def test_root_returns_info(self, client):
        response = client.get("/")
        assert response.status_code == 200
        assert "name" in response.json()
        assert response.json()["name"] == "Cortex-bren"


class TestPredictEndpoint:
    """Tests for predict endpoint."""

    def test_predict_requires_auth(self, client):
        response = client.post("/v1/predict", json={"inputs": [[1.0, 2.0]]})
        assert response.status_code == 401

    def test_predict_validates_input(self, client):
        headers = {"Authorization": "Bearer test-token-12345"}
        response = client.post(
            "/v1/predict",
            json={"inputs": []},
            headers=headers,
        )
        # Should fail validation
        assert response.status_code in [400, 422, 500]
