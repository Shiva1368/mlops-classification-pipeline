"""Tests for the FastAPI inference service."""
from fastapi.testclient import TestClient
from sklearn.datasets import load_breast_cancer

from src.api import create_app
from src.train import train


def test_health_reports_missing_model_artifacts(tmp_path):
    client = TestClient(create_app(tmp_path))
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "degraded", "model_loaded": False}


def test_model_info_and_prediction_work_after_training(tmp_path):
    train(tmp_path)
    client = TestClient(create_app(tmp_path))

    info_response = client.get("/model-info")
    assert info_response.status_code == 200
    info = info_response.json()
    assert info["model_type"] == "RandomForestClassifier"
    assert info["feature_count"] == 30
    assert len(info["feature_names"]) == 30

    sample = load_breast_cancer().data[0].tolist()
    prediction_response = client.post("/predict", json={"features": sample})
    assert prediction_response.status_code == 200
    prediction = prediction_response.json()
    assert prediction["predicted_label"] in info["target_names"]
    assert set(prediction["probabilities"]) == set(info["target_names"])
    assert abs(sum(prediction["probabilities"].values()) - 1.0) < 1e-8


def test_prediction_rejects_wrong_feature_count(tmp_path):
    train(tmp_path)
    client = TestClient(create_app(tmp_path))
    response = client.post("/predict", json={"features": [1.0, 2.0]})
    assert response.status_code == 422
    assert "Expected 30 features" in response.json()["detail"]


def test_prediction_rejects_non_finite_features(tmp_path):
    train(tmp_path)
    client = TestClient(create_app(tmp_path))
    payload = '{"features": [' + ",".join(["NaN"] * 30) + "]}"
    response = client.post(
        "/predict", content=payload, headers={"content-type": "application/json"}
    )
    assert response.status_code == 422
