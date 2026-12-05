import pytest

from backend.config import DEFAULT_INTENT_MODEL
from backend.engine.model_registry import get_model_metadata, ModelTask
from backend.engine.quantizer import (
    get_model_paths,
    export_to_onnx,
    quantize_to_int8
)
from backend.engine.inference import predict
from backend.engine.benchmark import run_benchmark
from backend.evaluation.evaluator import compare_fp32_vs_int8_evaluation


def test_intent_model_registry():
    meta = get_model_metadata(DEFAULT_INTENT_MODEL)
    assert meta is not None
    assert meta.task == ModelTask.INTENT
    assert meta.license == "Apache-2.0"
    assert meta.num_classes == 151
    assert meta.parameter_count_million == 66.95


def test_intent_quantization_pipeline():
    # 1. Export FP32 ONNX
    exp_res = export_to_onnx(DEFAULT_INTENT_MODEL)
    assert exp_res["fp32_size_mb"] > 0
    paths = get_model_paths(DEFAULT_INTENT_MODEL)
    assert paths["fp32_onnx"].exists()

    # 2. Quantize to INT8
    quant_res = quantize_to_int8(DEFAULT_INTENT_MODEL)
    assert quant_res["int8_size_mb"] > 0
    assert paths["int8_onnx"].exists()
    assert quant_res["int8_size_mb"] < quant_res["fp32_size_mb"]
    assert quant_res["compression_ratio"] > 1.5


def test_intent_inference_samples():
    sample1 = "Set an alarm for 6:30 AM tomorrow morning."
    sample2 = "What is the weather forecast for Seattle this weekend?"

    for prec in ["fp32", "int8"]:
        out1 = predict(sample1, DEFAULT_INTENT_MODEL, precision=prec)
        assert out1["predicted_label"] == "alarm"
        assert out1["confidence"] > 0.8
        assert out1["inference_time_ms"] > 0

        out2 = predict(sample2, DEFAULT_INTENT_MODEL, precision=prec)
        assert out2["predicted_label"] == "weather"
        assert out2["confidence"] > 0.8
        assert out2["inference_time_ms"] > 0


def test_intent_benchmark():
    texts = [
        "What is the current exchange rate from USD to EUR?",
        "Please cancel my hotel reservation for tonight."
    ]
    bench_res = run_benchmark(
        DEFAULT_INTENT_MODEL,
        test_texts=texts,
        runs_per_text=2,
        warmup_runs=1
    )
    assert bench_res["sample_count"] == 2
    assert bench_res["latency"]["fp32"]["median_ms"] > 0
    assert bench_res["latency"]["int8"]["median_ms"] > 0
    assert bench_res["agreement"]["agreement_rate_pct"] >= 50.0
    assert bench_res["model_sizes"]["compression_ratio"] > 1.5


def test_intent_evaluation_dataset():
    eval_res = compare_fp32_vs_int8_evaluation(
        DEFAULT_INTENT_MODEL,
        dataset_filename="test_intent.json"
    )
    assert eval_res["fp32"]["accuracy"] >= 0.85
    assert eval_res["int8"]["accuracy"] >= 0.85
    assert eval_res["fp32"]["macro_f1"] >= 0.80
    assert eval_res["int8"]["macro_f1"] >= 0.80
    assert len(eval_res["fp32"]["predictions"]) == 20
