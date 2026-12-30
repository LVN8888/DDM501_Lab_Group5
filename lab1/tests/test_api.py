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

    @pytest.mark.parametrize(
        "payload",
        [
            {"movie_id": "242"},
            {"user_id": "196"},
            {},
            {"user_id": "", "movie_id": "242"},
            {"user_id": "196", "movie_id": ""},
            {"user_id": 196, "movie_id": "242"},
        ],
        ids=[
            "missing-user-id",
            "missing-movie-id",
            "empty-body",
            "empty-user-id",
            "empty-movie-id",
            "numeric-user-id",
        ],
    )
    def test_predict_rejects_invalid_input(self, client, payload):
        assert predict(client, payload).status_code == 422

    def test_predict_without_model_returns_503(self, client, monkeypatch):
        monkeypatch.setattr(main, "model", None)

        response = predict(client, VALID_PAIR)

        assert response.status_code == 503
        assert response.json() == {"detail": "Model not loaded"}

    def test_predict_failure_returns_500_with_reason(self, client, monkeypatch):
        def fail(user_id, movie_id):
            raise RuntimeError("boom")

        monkeypatch.setattr(main.model, "predict", fail)

        response = predict(client, VALID_PAIR)

        assert response.status_code == 500
        assert response.json() == {"detail": "boom"}


class TestEdgeCases:
    """Edge case tests."""

    def test_predict_unknown_user(self, client):
        assert_valid_rating(predict(client, {"user_id": "999999", "movie_id": "242"}))

    def test_predict_unknown_movie(self, client):
        assert_valid_rating(predict(client, {"user_id": "196", "movie_id": "999999"}))

    def test_predict_special_characters_in_id(self, client):
        payload = {"user_id": "!@#$%^&*()", "movie_id": "phim số 1"}

        response = predict(client, payload)

        assert_valid_rating(response)
        assert response.json()["user_id"] == payload["user_id"]
        assert response.json()["movie_id"] == payload["movie_id"]


class TestModelInfoEndpoint:
    """Tests for the /model/info endpoint."""

    def test_model_info_returns_200(self, client):
        assert client.get("/model/info").status_code == 200

    def test_model_info_contains_version(self, client):
        data = client.get("/model/info").json()

        assert data["model_version"] == MODEL_VERSION
        assert data["is_loaded"] is True


class TestBatchPredictEndpoint:
    """Tests for the /predict/batch endpoint."""

    def test_batch_predict_multiple_items(self, client):
        pairs = [VALID_PAIR, {"user_id": "186", "movie_id": "302"}]

        response = client.post("/predict/batch", json={"predictions": pairs})

        assert response.status_code == 200
        data = response.json()
        assert data["total_count"] == len(pairs)
        # Same order as the request, and the same ratings as one-by-one calls
        assert data["predictions"] == [predict(client, pair).json() for pair in pairs]

    def test_batch_predict_empty_list(self, client):
        response = client.post("/predict/batch", json={"predictions": []})

        assert response.status_code == 200
        assert response.json() == {"predictions": [], "total_count": 0}

    def test_batch_predict_invalid_item_returns_422(self, client):
        response = client.post("/predict/batch", json={"predictions": [{"user_id": "196"}]})

        assert response.status_code == 422
