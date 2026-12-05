import time
import os
import psutil
from typing import List, Dict, Any, Optional
import numpy as np

from backend.config import DEFAULT_WARMUP_RUNS, DEFAULT_BENCHMARK_RUNS
from backend.engine.quantizer import quantize_to_int8, get_model_paths, get_file_size_mb
from backend.engine.inference import predict, session_manager


def get_current_process_memory_mb() -> float:
    process = psutil.Process(os.getpid())
    return round(process.memory_info().rss / (1024 * 1024), 2)


def compute_latency_stats(latencies: List[float]) -> Dict[str, float]:
    arr = np.array(latencies)
    return {
        "median_ms": round(float(np.median(arr)), 2),
        "mean_ms": round(float(np.mean(arr)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "min_ms": round(float(np.min(arr)), 2),
        "max_ms": round(float(np.max(arr)), 2),
        "std_ms": round(float(np.std(arr)), 2),
    }


def run_benchmark(
    model_id: str,
    test_texts: List[str],
    runs_per_text: int = DEFAULT_BENCHMARK_RUNS,
    warmup_runs: int = DEFAULT_WARMUP_RUNS
) -> Dict[str, Any]:
    """
    Conduct controlled FP32 vs INT8 empirical benchmarking on local hardware:
    1. Ensures ONNX FP32 and INT8 are generated.
    2. Measures model sizes and compression ratio.
    3. Executes warmup iterations.
    4. Measures raw inference latencies over repeated runs for both variants.
    5. Computes label agreement between FP32 and INT8.
    6. Measures peak memory footprint.
    """
    if not test_texts:
        raise ValueError("test_texts cannot be empty.")

    # Ensure quantized artifacts exist
    quant_meta = quantize_to_int8(model_id)

    # Pre-benchmark baseline memory
    mem_before_mb = get_current_process_memory_mb()

    # Warmup runs
    for _ in range(warmup_runs):
        predict(test_texts[0], model_id=model_id, precision="fp32")
        predict(test_texts[0], model_id=model_id, precision="int8")

    # Benchmarking FP32
    fp32_latencies = []
    fp32_predictions = []
    t_fp32_start = time.perf_counter()
    for text in test_texts:
        for _ in range(runs_per_text):
            res = predict(text, model_id=model_id, precision="fp32")
            fp32_latencies.append(res["inference_time_ms"])
        # Save sample prediction
        fp32_predictions.append(predict(text, model_id=model_id, precision="fp32"))
    fp32_total_bench_duration = time.perf_counter() - t_fp32_start

    mem_after_fp32_mb = get_current_process_memory_mb()

    # Benchmarking INT8
    int8_latencies = []
    int8_predictions = []
    t_int8_start = time.perf_counter()
    for text in test_texts:
        for _ in range(runs_per_text):
            res = predict(text, model_id=model_id, precision="int8")
            int8_latencies.append(res["inference_time_ms"])
        int8_predictions.append(predict(text, model_id=model_id, precision="int8"))
    int8_total_bench_duration = time.perf_counter() - t_int8_start

    mem_after_int8_mb = get_current_process_memory_mb()

    # Statistics
    fp32_stats = compute_latency_stats(fp32_latencies)
    int8_stats = compute_latency_stats(int8_latencies)

    # Agreement rate across test samples
    matches = sum(
        1 for p32, p8 in zip(fp32_predictions, int8_predictions)
        if p32["predicted_label"] == p8["predicted_label"]
    )
    agreement_rate_pct = round((matches / len(test_texts)) * 100, 2)

    speedup_ratio = round(fp32_stats["median_ms"] / int8_stats["median_ms"], 2) if int8_stats["median_ms"] > 0 else 1.0

    return {
        "model_id": model_id,
        "sample_count": len(test_texts),
        "runs_per_sample": runs_per_text,
        "total_inferences_per_variant": len(fp32_latencies),
        "model_sizes": {
            "fp32_size_mb": quant_meta["fp32_size_mb"],
            "int8_size_mb": quant_meta["int8_size_mb"],
            "compression_ratio": quant_meta["compression_ratio"],
            "size_reduction_pct": quant_meta["size_reduction_pct"],
        },
        "latency": {
            "fp32": fp32_stats,
            "int8": int8_stats,
            "speedup_ratio": speedup_ratio,
            "latency_reduction_pct": round((1.0 - (int8_stats["median_ms"] / fp32_stats["median_ms"])) * 100, 2) if fp32_stats["median_ms"] > 0 else 0.0
        },
        "agreement": {
            "agreement_rate_pct": agreement_rate_pct,
            "matching_predictions": matches,
            "total_tested": len(test_texts)
        },
        "memory": {
            "baseline_mb": mem_before_mb,
            "post_fp32_mb": mem_after_fp32_mb,
            "post_int8_mb": mem_after_int8_mb
        },
        "sample_comparisons": [
            {
                "text": p32["text"][:60] + "..." if len(p32["text"]) > 60 else p32["text"],
                "fp32_label": p32["predicted_label"],
                "fp32_conf": p32["confidence"],
                "int8_label": p8["predicted_label"],
                "int8_conf": p8["confidence"],
                "match": p32["predicted_label"] == p8["predicted_label"]
            }
            for p32, p8 in zip(fp32_predictions, int8_predictions)
        ]
    }
