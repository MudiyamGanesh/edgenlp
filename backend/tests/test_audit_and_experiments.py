"""
EdgeNLP - Test Suite for Audit and Experiment Artifacts & Logic
Tests dataset split integrity, threshold selection isolation, Wilson CI metric computations,
quantization artifact validity, and result schemas.
"""

import json
from pathlib import Path
import pytest
import numpy as np
import onnx

from backend.config import DATA_DIR, RESULTS_DIR, MODELS_CACHE_DIR, DEFAULT_SENTIMENT_MODEL
from backend.engine.quantizer import get_model_paths

def test_sst2_dataset_split_integrity():
    """Verify official SST-2 validation split integrity and absence of sentence-level distillation contamination."""
    val_file = DATA_DIR / "test_sentiment_full.json"
    assert val_file.exists(), "Official SST-2 validation split missing"
    with open(val_file, "r", encoding="utf-8") as f:
        val_data = json.load(f)

    samples = val_data.get("samples", [])
    assert len(samples) == 1821, f"Expected 1821 validation samples, got {len(samples)}"

    labels = set(s["label"] for s in samples)
    assert labels == {0, 1}, f"Unexpected label set: {labels}"

    # Verify disjointness with calibration/distillation train subset for full sentences
    train_file = DATA_DIR / "sst2_distill_train.json"
    if train_file.exists():
        with open(train_file, "r", encoding="utf-8") as f:
            train_data = json.load(f)
        val_sentences = set(s["text"].strip().lower() for s in samples if len(s["text"].split()) > 2)
        train_sentences = set(s["text"].strip().lower() for s in train_data.get("samples", []) if len(s["text"].split()) > 2)
        sentence_overlap = val_sentences.intersection(train_sentences)
        # Verify no multi-word sentence overlap between training and validation sets
        assert len(sentence_overlap) == 0, f"Found {len(sentence_overlap)} overlapping sentences between train and validation split!"

def test_expanded_intent_benchmark_splits():
    """Verify expanded 10-category benchmark split balance and leakage isolation."""
    all_path = DATA_DIR / "intent_matching_eval_expanded.json"
    val_path = DATA_DIR / "intent_matching_eval_expanded_validation.json"
    test_path = DATA_DIR / "intent_matching_eval_expanded_test.json"

    assert all_path.exists() and val_path.exists() and test_path.exists()

    with open(all_path, "r", encoding="utf-8") as f:
        all_samples = json.load(f)
    with open(val_path, "r", encoding="utf-8") as f:
        val_samples = json.load(f)
    with open(test_path, "r", encoding="utf-8") as f:
        test_samples = json.load(f)

    assert len(all_samples) == 120, f"Expected 120 total samples, got {len(all_samples)}"
    assert len(val_samples) == 60, f"Expected 60 validation samples, got {len(val_samples)}"
    assert len(test_samples) == 60, f"Expected 60 test samples, got {len(test_samples)}"

    # Check 10 candidate categories
    categories = set(s.get("expected_intent") for s in all_samples if s.get("expected_intent") != "__unmatched__")
    assert len(categories) == 10, f"Expected 10 in-domain categories, found {len(categories)}"

    # Check out-of-scope balance
    val_oos = [s for s in val_samples if s.get("expected_intent") == "__unmatched__"]
    test_oos = [s for s in test_samples if s.get("expected_intent") == "__unmatched__"]
    assert len(val_oos) == 20, f"Expected 20 validation OOS samples, got {len(val_oos)}"
    assert len(test_oos) == 20, f"Expected 20 test OOS samples, got {len(test_oos)}"

    # Check zero overlap between validation and test queries
    val_texts = set(s["text"].strip().lower() for s in val_samples)
    test_texts = set(s["text"].strip().lower() for s in test_samples)
    overlap = val_texts.intersection(test_texts)
    assert len(overlap) == 0, f"Leakage detected! {len(overlap)} identical queries across splits."

def test_wilson_confidence_interval_computation():
    """Verify mathematical correctness of Wilson score 95% confidence interval."""
    from backend.evaluation.eval_sst2_full import compute_wilson_score_interval
    # 900 correct out of 1000 trials (90.0% accuracy)
    low, high = compute_wilson_score_interval(900, 1000, confidence=0.95)
    # Expected Wilson 95% CI is approximately [0.880, 0.917]
    assert 0.875 <= low <= 0.885, f"Lower bound {low} outside expected interval"
    assert 0.915 <= high <= 0.925, f"Upper bound {high} outside expected interval"
    assert low < 0.900 < high

def test_static_quantization_artifact_integrity():
    """Verify that model_static_int8.onnx exists, is valid ONNX, and contains QDQ nodes."""
    paths = get_model_paths(DEFAULT_SENTIMENT_MODEL)
    static_path = paths["static_int8_onnx"]
    assert static_path.exists(), f"Static INT8 artifact not found at {static_path}"

    model = onnx.load(str(static_path))
    onnx.checker.check_model(model)

    op_types = set(node.op_type for node in model.graph.node)
    assert "QuantizeLinear" in op_types or "DequantizeLinear" in op_types, "Static model lacks QDQ nodes"

def test_experiment_output_schemas():
    """Verify all machine-readable output schemas from Phase 2 experiments."""
    exp1_file = RESULTS_DIR / "eval_sentiment_full.json"
    exp2_file = RESULTS_DIR / "eval_intent_expanded.json"
    exp3_file = RESULTS_DIR / "memory_profile.json"
    exp4_file = RESULTS_DIR / "quantization_comparison.json"

    assert exp1_file.exists(), "EXP-REQ-01 output missing"
    assert exp2_file.exists(), "EXP-REQ-02 output missing"
    assert exp3_file.exists(), "EXP-REQ-03 output missing"
    assert exp4_file.exists(), "EXP-REQ-04 output missing"

    with open(exp1_file, "r", encoding="utf-8") as f:
        d1 = json.load(f)
        assert d1.get("experiment_id") == "EXP-REQ-01"
        assert len(d1.get("variants", [])) == 6

    with open(exp2_file, "r", encoding="utf-8") as f:
        d2 = json.load(f)
        assert d2.get("experiment_id") == "EXP-REQ-02"
        assert d2.get("selected_threshold_from_validation") is not None
        assert "test_results_selected_threshold" in d2

    with open(exp3_file, "r", encoding="utf-8") as f:
        d3 = json.load(f)
        assert d3.get("experiment_id") == "EXP-REQ-03"
        assert len(d3.get("variants", [])) >= 6

    with open(exp4_file, "r", encoding="utf-8") as f:
        d4 = json.load(f)
        assert d4.get("experiment_id") == "EXP-REQ-04"
        assert len(d4.get("variants", [])) == 3
