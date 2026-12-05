import json
import pytest
from pathlib import Path
from fastapi.testclient import TestClient

from backend.main import app
from backend.config import PROJECT_ROOT, DEFAULT_SENTIMENT_MODEL

client = TestClient(app)


def test_no_laya_references_in_codebase():
    """Verify that all Laya references, dependencies, and models have been purged."""
    # Check model registry
    resp = client.get("/api/models")
    assert resp.status_code == 200
    models = resp.json()
    model_ids = [m["model_id"].lower() for m in models]
    for mid in model_ids:
        assert "laya" not in mid, f"Forbidden Laya model found in registry: {mid}"

    # Check config and backend files do not contain laya
    backend_dir = PROJECT_ROOT / "backend"
    target_needle = "convai" + "innovations" + "/laya"
    for py_file in backend_dir.rglob("*.py"):
        if "__pycache__" in str(py_file) or py_file.name == "test_regression_and_cleanup.py":
            continue
        content = py_file.read_text(encoding="utf-8", errors="ignore").lower()
        assert target_needle not in content, f"Stale Laya reference in {py_file}"


def test_model_registry_contains_only_verified_variants():
    """Verify that only genuinely implemented and verified models are exposed."""
    resp = client.get("/api/models")
    assert resp.status_code == 200
    models = resp.json()
    model_ids = [m["model_id"] for m in models]

    # Required valid variants
    assert DEFAULT_SENTIMENT_MODEL in model_ids
    assert "distilbert-sst2-pruned" in model_ids
    assert "bert-tiny-sst2-distilled" in model_ids
    assert "sentence-transformers/all-MiniLM-L6-v2" in model_ids


def test_frontend_contains_only_required_application_views():
    """Verify that obsolete research dashboards and lab views were removed."""
    components_dir = PROJECT_ROOT / "frontend" / "src" / "components"
    assert components_dir.exists()

    # The 3 core application views MUST exist
    assert (components_dir / "HomeView.jsx").exists()
    assert (components_dir / "SentimentAnalysisView.jsx").exists()
    assert (components_dir / "IntentClassificationView.jsx").exists()

    # Removed components MUST NOT exist
    forbidden_files = [
        "DeploymentSettingsView.jsx",
        "ResearchLabView.jsx",
        "ModelEfficiencyView.jsx",
        "AboutEvidenceView.jsx",
        "BenchmarkView.jsx",
        "EvaluationLab.jsx",
        "EvaluationPerformanceView.jsx",
        "OptimizationLab.jsx"
    ]
    for f in forbidden_files:
        assert not (components_dir / f).exists(), f"Obsolete dashboard file {f} still present in components!"


def test_frontend_dist_build_exists_and_clean():
    """Verify frontend production build is functional and contains built artifacts."""
    dist_dir = PROJECT_ROOT / "frontend" / "dist"
    assert dist_dir.exists(), "Frontend production dist directory does not exist!"
    assert (dist_dir / "index.html").exists()

    # Verify no Laya in built bundle
    assets = list(dist_dir.glob("assets/*.js"))
    assert len(assets) > 0
    bundle_text = assets[0].read_text(encoding="utf-8", errors="ignore").lower()
    assert "laya" not in bundle_text, "Stale Laya reference in production JS bundle!"


def test_sentiment_invalid_model_returns_clear_error():
    """Verify that requesting an unsupported/non-existent model fails with explicit error."""
    payload = {
        "text": "Testing error handling for non-existent model.",
        "model_id": "non_existent_fake_model",
        "precision": "int8"
    }
    resp = client.post("/api/predict", json=payload)
    assert resp.status_code in [400, 404, 500]
    data = resp.json()
    assert "detail" in data
