"""Tests for the Flask routes, using Flask's built-in test client (no server needed)."""
import pytest

from app.main import app

VALID_READING = {"Temperature": 21.6, "Humidity": 24.39, "Light": 473.0,
                 "CO2": 812.0, "HumidityRatio": 0.003888}


@pytest.fixture
def client():
    app.config["TESTING"] = True
    return app.test_client()


def test_health_reports_model_loaded(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.get_json() == {"status": "healthy", "model_loaded": True}


def test_pages_load(client):
    assert client.get("/").status_code == 200
    assert client.get("/predict").status_code == 200


def test_predict_returns_a_prediction(client):
    response = client.post("/predict", json=VALID_READING)
    data = response.get_json()
    assert response.status_code == 200
    assert data["prediction"] == 1
    assert data["status"] == "Occupied"
    assert "recommendation" in data


def test_api_predict_alias_gives_the_same_result(client):
    first = client.post("/predict", json=VALID_READING).get_json()
    second = client.post("/api/predict", json=VALID_READING).get_json()
    assert first == second


def test_missing_value_returns_400_with_field_errors(client):
    reading = dict(VALID_READING)
    del reading["Light"]
    response = client.post("/predict", json=reading)
    assert response.status_code == 400
    assert "Light" in response.get_json()["fields"]


def test_body_that_is_not_json_returns_400(client):
    response = client.post("/predict", data="Temperature=21.6", content_type="text/plain")
    assert response.status_code == 400
    assert "error" in response.get_json()


def test_api_docs_are_served(client):
    assert client.get("/docs").status_code == 200
    spec = client.get("/openapi.json").get_json()
    assert spec["openapi"].startswith("3.")
    assert {"/health", "/predict", "/api/predict"} <= set(spec["paths"])
