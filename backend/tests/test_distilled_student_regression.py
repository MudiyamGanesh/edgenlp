"""Regression test suite for EdgeNLP Distilled Student sentiment classification.

Diagnoses, validates, and prevents regression of:
1. Exact reported failure sentence ("The battery efficiency and execution speed on this device exceeded all my expectations!")
2. Balanced domain and technical sentiment cases
3. Label mapping and output index semantics (index 0 = NEGATIVE, index 1 = POSITIVE)
4. Cross-runtime parity (PyTorch, ONNX FP32, ONNX INT8)
5. End-to-end API inference via FastAPI endpoint
6. Output dimension preservation and quantization sanity checks
"""

import json
import pytest
import numpy as np
import torch
import onnxruntime as ort
from pathlib import Path
from fastapi.testclient import TestClient
from transformers import AutoTokenizer

from backend.main import app
from backend.config import PROJECT_ROOT, MODELS_CACHE_DIR
from backend.engine.inference import predict, session_manager
from backend.engine.quantizer import get_model_paths, get_file_size_mb
from backend.engine.model_registry import get_model_metadata

client = TestClient(app)
STUDENT_MODEL_ID = "bert-tiny-sst2-distilled"
REPORTED_FAILURE_SENTENCE = "The battery efficiency and execution speed on this device exceeded all my expectations!"


def test_reported_failure_sentence_positive_across_runtimes():
    """Verify that the reported sentence is classified as POSITIVE with high confidence across all runtimes."""
    for precision in ["pytorch", "fp32", "int8"]:
        res = predict(REPORTED_FAILURE_SENTENCE, STUDENT_MODEL_ID, precision=precision)
        assert res["predicted_label"] == "POSITIVE", (
            f"Regression! Reported sentence failed on runtime '{precision}': "
            f"predicted {res['predicted_label']} with confidence {res['confidence']}"
        )
        assert res["confidence"] > 0.85, (
            f"Confidence too low on runtime '{precision}': {res['confidence']}"
        )
        assert res["inference_time_ms"] > 0
        assert res["token_count"] > 0


def test_student_balanced_domain_cases():
    """Test a balanced set of clear positive and negative sentences in general and tech/edge domains."""
    test_cases = [
        # (text, expected_label, description)
        ("The battery efficiency and execution speed on this device exceeded all my expectations!", "POSITIVE", "Reported failure"),
        ("This edge model runs blazingly fast with remarkable accuracy and low memory footprint.", "POSITIVE", "Tech positive"),
        ("A truly delightful, brilliant, and deeply satisfying achievement.", "POSITIVE", "General positive"),
        ("Exceptional optimization and seamless responsiveness on resource-constrained devices.", "POSITIVE", "Edge positive"),
        ("The application constantly crashes, leaks memory, and suffers from terrible latency.", "NEGATIVE", "Tech negative"),
        ("A completely unwatchable, agonizingly boring, and atrocious failure.", "NEGATIVE", "General negative"),
        ("Extreme battery drain, frequent freezes, and unacceptable execution delays.", "NEGATIVE", "Edge negative"),
        ("Terrible throughput, botched execution, and completely unusable results.", "NEGATIVE", "Domain negative"),
    ]

    for text, expected_label, desc in test_cases:
        for precision in ["fp32", "int8", "pytorch"]:
            res = predict(text, STUDENT_MODEL_ID, precision=precision)
            assert res["predicted_label"] == expected_label, (
                f"Failed case '{desc}' on {precision}: expected {expected_label}, "
                f"got {res['predicted_label']} (confidence={res['confidence']:.4f}) for text: '{text}'"
            )


def test_student_label_mapping_semantics():
    """Verify that the model architecture and registry preserve consistent label mapping:
    Index 0 MUST be NEGATIVE, Index 1 MUST be POSITIVE.
    """
    meta = get_model_metadata(STUDENT_MODEL_ID)
    assert meta is not None
    assert meta.classes == ["NEGATIVE", "POSITIVE"]
    assert meta.classes[0] == "NEGATIVE"
    assert meta.classes[1] == "POSITIVE"

    # Check the PyTorch model config
    pt_model = session_manager.get_pytorch_model(STUDENT_MODEL_ID)
    assert pt_model.config.id2label[0] == "NEGATIVE"
    assert pt_model.config.id2label[1] == "POSITIVE"
    assert pt_model.config.num_labels == 2


def test_cross_runtime_logits_consistency():
    """Verify that PyTorch, ONNX FP32, and ONNX INT8 produce consistent logits and identical class predictions.
    
    Note on quantization divergence:
    Dynamic INT8 quantization uses uint8 activation quantization and int8 weight quantization,
    which introduces small bounded numeric differences compared to FP32, but must preserve
    the argmax prediction on clear inputs.
    """
    paths = get_model_paths(STUDENT_MODEL_ID)
    tokenizer = session_manager.get_tokenizer(STUDENT_MODEL_ID)
    pt_model = session_manager.get_pytorch_model(STUDENT_MODEL_ID)
    pt_model.eval()

    test_sentences = [
        REPORTED_FAILURE_SENTENCE,
        "Super fast inference and lightweight deployment.",
        "Terrible performance, broken features, and horrible design."
    ]

    for sentence in test_sentences:
        inputs = tokenizer(sentence, return_tensors="pt", max_length=128, truncation=True, padding=True)
        with torch.no_grad():
            pt_out = pt_model(**inputs)
            pt_logits = pt_out.logits.squeeze(0).numpy()
            pt_pred = int(np.argmax(pt_logits))

        # ONNX FP32
        ort_fp32 = ort.InferenceSession(str(paths["fp32_onnx"]))
        fp32_inputs = {
            "input_ids": inputs["input_ids"].numpy(),
            "attention_mask": inputs["attention_mask"].numpy()
        }
        fp32_logits = ort_fp32.run(None, fp32_inputs)[0].squeeze(0)
        fp32_pred = int(np.argmax(fp32_logits))

        # ONNX INT8
        ort_int8 = ort.InferenceSession(str(paths["int8_onnx"]))
        int8_logits = ort_int8.run(None, fp32_inputs)[0].squeeze(0)
        int8_pred = int(np.argmax(int8_logits))

        # Assert PyTorch and ONNX FP32 are nearly bit-exact (tolerance 1e-4)
        np.testing.assert_allclose(pt_logits, fp32_logits, atol=1e-4, err_msg="PyTorch vs FP32 ONNX mismatch")
        assert pt_pred == fp32_pred == int8_pred, (
            f"Class prediction mismatch across runtimes for sentence '{sentence}': "
            f"PT={pt_pred}, FP32={fp32_pred}, INT8={int8_pred}"
        )


def test_api_predict_uses_distilled_student():
    """Verify that the FastAPI endpoint /api/predict correctly routes to the distilled student model."""
    payload = {
        "text": REPORTED_FAILURE_SENTENCE,
        "model_id": STUDENT_MODEL_ID,
        "precision": "int8"
    }
    resp = client.post("/api/predict", json=payload)
    assert resp.status_code == 200
    data = resp.json()

    assert data["model_id"] == STUDENT_MODEL_ID
    assert data["precision"] == "int8"
    assert data["predicted_label"] == "POSITIVE"
    assert data["confidence"] > 0.85
    assert data["class_scores"]["POSITIVE"] > 0.85
    assert data["class_scores"]["NEGATIVE"] < 0.15
    assert data["inference_time_ms"] > 0


def test_student_artifacts_size_and_quantization_ratio():
    """Verify artifact file integrity, sizes, and compression ratios."""
    paths = get_model_paths(STUDENT_MODEL_ID)
    pt_checkpoint = paths["dir"] / "student_model.pt"
    assert pt_checkpoint.exists()
    assert paths["fp32_onnx"].exists()
    assert paths["int8_onnx"].exists()
    assert paths["metadata"].exists()

    pt_size = get_file_size_mb(pt_checkpoint)
    fp32_size = get_file_size_mb(paths["fp32_onnx"])
    int8_size = get_file_size_mb(paths["int8_onnx"])

    assert 15.0 < fp32_size < 20.0, f"Unexpected FP32 size: {fp32_size} MB"
    assert 3.5 < int8_size < 5.0, f"Unexpected INT8 size: {int8_size} MB"
    assert fp32_size / int8_size > 3.0, "Expected >3x compression from FP32 to INT8"
