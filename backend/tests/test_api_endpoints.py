import pytest
from fastapi.testclient import TestClient

from backend.main import app
from backend.config import DEFAULT_SENTIMENT_MODEL

client = TestClient(app)


def test_api_health():
    response = client.get("/api/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "cpu_cores_logical" in data["system"]
    assert data["system"]["total_ram_gb"] > 0


def test_api_models():
    response = client.get("/api/models")
    assert response.status_code == 200
    models = response.json()
    assert len(models) >= 2
    sentiment_model = next((m for m in models if m["model_id"] == DEFAULT_SENTIMENT_MODEL), None)
    assert sentiment_model is not None
    assert sentiment_model["status"]["fp32_ready"] is True
    assert sentiment_model["status"]["int8_ready"] is True
    assert sentiment_model["status"]["int8_size_mb"] > 0


def test_api_predict():
    payload = {
        "text": "This edge-AI prototype exhibits incredible performance and responsiveness!",
        "model_id": DEFAULT_SENTIMENT_MODEL,
        "precision": "int8"
    }
    response = client.post("/api/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["predicted_label"] == "POSITIVE"
    assert data["confidence"] > 0.8
    assert data["precision"] == "int8"
    assert data["inference_time_ms"] > 0
    assert data["token_count"] > 0


def test_api_benchmark_endpoint():
    payload = {
        "model_id": DEFAULT_SENTIMENT_MODEL,
        "texts": [
            "Outstanding energy efficiency on embedded processor.",
            "Excessive thermal throttling and poor battery life."
        ],
        "runs_per_text": 2,
        "warmup_runs": 1
    }
    response = client.post("/api/benchmark", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "latency" in data
    assert data["latency"]["fp32"]["median_ms"] > 0
    assert data["latency"]["int8"]["median_ms"] > 0
    assert data["model_sizes"]["compression_ratio"] > 1.5


def test_api_evaluate_and_export():
    eval_payload = {
        "model_id": DEFAULT_SENTIMENT_MODEL,
        "dataset": "test_sentiment.json"
    }
    eval_resp = client.post("/api/evaluate", json=eval_payload)
    assert eval_resp.status_code == 200
    eval_data = eval_resp.json()
    assert eval_data["fp32"]["accuracy"] > 0.8
    assert eval_data["int8"]["accuracy"] > 0.8

    # Test JSON export
    json_export = client.get(f"/api/export?export_type=json&target=evaluation&model_id={DEFAULT_SENTIMENT_MODEL}")
    assert json_export.status_code == 200
    assert json_export.headers["content-type"] == "application/json"

    # Test CSV export
    csv_export = client.get(f"/api/export?export_type=csv&target=evaluation&model_id={DEFAULT_SENTIMENT_MODEL}")
    assert csv_export.status_code == 200
    assert "text/csv" in csv_export.headers["content-type"]
    assert "POSITIVE" in csv_export.text
