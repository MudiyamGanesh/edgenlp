import pytest
from pathlib import Path
from fastapi.testclient import TestClient

from backend.main import app
from backend.config import MODELS_CACHE_DIR, PROJECT_ROOT
from backend.engine.inference import predict
from backend.engine.quantizer import get_model_paths, get_file_size_mb

client = TestClient(app)


def test_pruning_artifacts_and_inference():
    """Verify magnitude pruned model artifacts and inference execution."""
    paths = get_model_paths("distilbert-sst2-pruned")
    assert paths["fp32_onnx"].exists(), "Pruned FP32 ONNX model missing"
    assert paths["int8_onnx"].exists(), "Pruned INT8 ONNX model missing"
    assert paths["metadata"].exists(), "Pruning metadata JSON missing"

    size_fp32 = get_file_size_mb(paths["fp32_onnx"])
    size_int8 = get_file_size_mb(paths["int8_onnx"])
    assert size_fp32 > 200.0
    assert size_int8 < 80.0

    # Live prediction on both FP32 and INT8
    out_fp32 = predict("Fast and efficient execution on local edge devices.", "distilbert-sst2-pruned", "fp32")
    assert out_fp32["predicted_label"] == "POSITIVE"
    assert out_fp32["inference_time_ms"] > 0

    out_int8 = predict("Sluggish performance and constant battery drain.", "distilbert-sst2-pruned", "int8")
    assert out_int8["predicted_label"] == "NEGATIVE"
    assert out_int8["inference_time_ms"] > 0


def test_distillation_artifacts_and_inference():
    """Verify knowledge distillation student artifacts and inference execution."""
    paths = get_model_paths("bert-tiny-sst2-distilled")
    assert paths["fp32_onnx"].exists(), "Distilled student FP32 ONNX missing"
    assert paths["int8_onnx"].exists(), "Distilled student INT8 ONNX missing"
    assert paths["metadata"].exists(), "Distillation metadata missing"

    size_fp32 = get_file_size_mb(paths["fp32_onnx"])
    size_int8 = get_file_size_mb(paths["int8_onnx"])
    assert size_fp32 < 20.0, f"Expected student FP32 < 20MB, got {size_fp32}MB"
    assert size_int8 < 5.0, f"Expected student INT8 < 5MB, got {size_int8}MB"

    # Live prediction on student
    out_pos = predict("A wonderful and delightfully smooth edge application.", "bert-tiny-sst2-distilled", "int8")
    assert out_pos["predicted_label"] == "POSITIVE"
    assert out_pos["inference_time_ms"] > 0

    out_neg = predict("A completely dreadful, broken, and agonizingly slow experience.", "bert-tiny-sst2-distilled", "int8")
    assert out_neg["predicted_label"] == "NEGATIVE"
    assert out_neg["inference_time_ms"] > 0


def test_mobile_package_and_manifest():
    """Verify ONNX Runtime Mobile packaging and operator compatibility."""
    mobile_dir = MODELS_CACHE_DIR / "mobile"
    mobile_model = mobile_dir / "edgenlp_sentiment_mobile_int8.onnx"
    manifest_file = mobile_dir / "mobile_manifest.json"

    assert mobile_model.exists(), "Mobile INT8 ONNX model missing"
    assert manifest_file.exists(), "Mobile manifest JSON missing"

    size_mb = get_file_size_mb(mobile_model)
    assert size_mb < 5.0, f"Expected mobile model < 5MB, got {size_mb}MB"

    import json
    with open(manifest_file, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    assert manifest["format"] == "ONNX Runtime Mobile (ORT Mobile)"
    assert manifest["unique_operator_count"] > 20
    assert manifest["mobile_compatibility"]["android_onnxruntime_mobile"] is True


def test_microcontroller_feasibility_analysis():
    """Verify microcontroller static analysis report and C header generation."""
    embedded_dir = PROJECT_ROOT / "embedded"
    report_file = embedded_dir / "microcontroller_feasibility.json"
    header_file = embedded_dir / "student_mcu_model.h"

    assert report_file.exists(), "Microcontroller feasibility report missing"
    assert header_file.exists(), "Microcontroller C header missing"

    import json
    with open(report_file, "r", encoding="utf-8") as f:
        report = json.load(f)

    # DistilBERT FP32 must be infeasible on STM32F4
    f4_compat = report["model_matrix"]["DistilBERT_FP32"]["compatibility"]["STM32F401RE_CortexM4"]
    assert "INFEASIBLE" in f4_compat["verdict"]

    # Student INT8 must be feasible on SBC
    sbc_compat = report["model_matrix"]["BERT_Tiny_INT8"]["compatibility"]["CortexA_SBC_Baseline"]
    assert sbc_compat["verdict"] == "FEASIBLE"


def test_api_comparison_route():
    """Verify FastAPI route for multi-variant model compression comparison."""
    res = client.get("/api/models/comparison")
    assert res.status_code == 200
    data = res.json()
    assert "variants" in data
    assert len(data["variants"]) == 6

    # Verify student INT8 variant is present with high compression
    student_variant = next(v for v in data["variants"] if v["id"] == "distilled_int8")
    assert student_variant["raw_size_mb"] < 5.0
    assert student_variant["parameters"] < 5_000_000

    # Verify that the exclusive deployment route has been removed
    res_deploy = client.get("/api/deploy/mobile-specs")
    assert res_deploy.status_code == 404
