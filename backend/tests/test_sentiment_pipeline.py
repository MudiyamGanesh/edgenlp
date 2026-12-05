import pytest
from pathlib import Path

from backend.config import DEFAULT_SENTIMENT_MODEL, DATA_DIR
from backend.engine.model_registry import get_model_metadata, ModelTask
from backend.engine.quantizer import (
    get_model_paths,
    export_to_onnx,
    quantize_to_int8,
    get_file_size_mb
)
from backend.engine.inference import predict
from backend.engine.benchmark import run_benchmark
from backend.evaluation.evaluator import compare_fp32_vs_int8_evaluation


def test_model_registry_sentiment():
    meta = get_model_metadata(DEFAULT_SENTIMENT_MODEL)
    assert meta is not None
    assert meta.task == ModelTask.SENTIMENT
    assert meta.license == "Apache-2.0"
    assert "POSITIVE" in meta.classes
    assert "NEGATIVE" in meta.classes
    assert meta.parameter_count_million == 66.95


def test_quantization_pipeline():
    # 1. Export to ONNX FP32
    exp_res = export_to_onnx(DEFAULT_SENTIMENT_MODEL)
    assert exp_res["fp32_size_mb"] > 0
    paths = get_model_paths(DEFAULT_SENTIMENT_MODEL)
    assert paths["fp32_onnx"].exists()

    # 2. Dynamic INT8 Quantization
    quant_res = quantize_to_int8(DEFAULT_SENTIMENT_MODEL)
    assert quant_res["int8_size_mb"] > 0
    assert paths["int8_onnx"].exists()
    assert quant_res["int8_size_mb"] < quant_res["fp32_size_mb"]
    assert quant_res["compression_ratio"] > 1.5


def test_inference_sentiment_positive_and_negative():
    positive_sample = "This is a truly brilliant, thrilling, and delightful masterpiece!"
    negative_sample = "A completely atrocious, unwatchable trainwreck and boring mess."

    for prec in ["fp32", "int8", "pytorch"]:
        pos_out = predict(positive_sample, DEFAULT_SENTIMENT_MODEL, precision=prec)
        assert pos_out["predicted_label"] == "POSITIVE"
        assert pos_out["confidence"] > 0.85
        assert pos_out["inference_time_ms"] > 0
        assert pos_out["token_count"] > 0

        neg_out = predict(negative_sample, DEFAULT_SENTIMENT_MODEL, precision=prec)
        assert neg_out["predicted_label"] == "NEGATIVE"
        assert neg_out["confidence"] > 0.85
        assert neg_out["inference_time_ms"] > 0


def test_benchmark_runs():
    texts = [
        "Wonderful performance and stellar battery efficiency on mobile hardware.",
        "Constant throttling, slow response, and abysmal user experience."
    ]
    bench_res = run_benchmark(
        DEFAULT_SENTIMENT_MODEL,
        test_texts=texts,
        runs_per_text=3,
        warmup_runs=1
    )
    assert bench_res["sample_count"] == 2
    assert bench_res["latency"]["fp32"]["median_ms"] > 0
    assert bench_res["latency"]["int8"]["median_ms"] > 0
    assert bench_res["agreement"]["agreement_rate_pct"] >= 50.0
    assert bench_res["model_sizes"]["compression_ratio"] > 1.5


def test_evaluation_sentiment_dataset():
    eval_res = compare_fp32_vs_int8_evaluation(
        DEFAULT_SENTIMENT_MODEL,
        dataset_filename="test_sentiment.json"
    )
    assert eval_res["fp32"]["accuracy"] > 0.8
    assert eval_res["int8"]["accuracy"] > 0.8
    assert eval_res["fp32"]["macro_f1"] > 0.8
    assert eval_res["int8"]["macro_f1"] > 0.8
    assert len(eval_res["fp32"]["predictions"]) == 20
