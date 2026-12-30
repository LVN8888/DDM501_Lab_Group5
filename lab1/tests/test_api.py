"""
Unit tests for Movie Rating Prediction API.

Run tests with:
    pytest tests/ -v
    pytest tests/ -v --cov=app --cov-report=html
"""

import pytest
from fastapi.testclient import TestClient

from app import main
from app.config import MODEL_VERSION

VALID_PAIR = {"user_id": "196", "movie_id": "242"}


@pytest.fixture(scope="module")
def client():
    """Test client that runs the startup event, so the model is loaded."""
    with TestClient(main.app) as test_client:
        yield test_client


def predict(client, payload):
    return client.post("/predict", json=payload)


def assert_valid_rating(response):
    assert response.status_code == 200
    assert 1.0 <= response.json()["predicted_rating"] <= 5.0


class TestHealthEndpoint:
    """Tests for the /health endpoint."""

    def test_health_check_returns_200(self, client):
        assert client.get("/health").status_code == 200

    def test_health_check_reports_loaded_model(self, client):
        assert client.get("/health").json() == {"status": "healthy", "model_loaded": True}

    def test_health_check_reports_missing_model(self, client, monkeypatch):
        monkeypatch.setattr(main, "model", None)

        assert client.get("/health").json() == {"status": "unhealthy", "model_loaded": False}


class TestRootEndpoint:
    """Tests for the / endpoint."""

    def test_root_returns_200(self, client):
        assert client.get("/").status_code == 200

    def test_root_contains_api_info(self, client):
        data = client.get("/").json()

        assert "name" in data
        assert "version" in data
        assert "docs" in data


class TestPredictEndpoint:
    """Tests for the /predict endpoint."""

    def test_predict_valid_input(self, client):
        assert_valid_rating(predict(client, VALID_PAIR))

    def test_predict_response_format(self, client):
        data = predict(client, VALID_PAIR).json()

        assert set(data) == {"user_id", "movie_id", "predicted_rating", "model_version"}
        assert data["user_id"] == VALID_PAIR["user_id"]
        assert data["movie_id"] == VALID_PAIR["movie_id"]
        assert data["model_version"] == MODEL_VERSION
