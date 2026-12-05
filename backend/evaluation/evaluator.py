import json
import time
from pathlib import Path
from typing import Dict, Any, List, Optional
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

from backend.config import DATA_DIR, RESULTS_DIR
from backend.engine.inference import predict


def load_dataset(dataset_filename: str) -> List[Dict[str, Any]]:
    path = DATA_DIR / dataset_filename
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict) and "samples" in data:
        return data["samples"]
    return data


def evaluate_model(
    model_id: str,
    dataset_filename: str = "test_sentiment.json",
    precision: str = "fp32"
) -> Dict[str, Any]:
    """
    Run empirical research evaluation on ground-truth labeled test dataset.
    Computes Accuracy, Macro-F1, Weighted-F1, per-class metrics, and execution latency.
    """
    samples = load_dataset(dataset_filename)
    if not samples:
        raise ValueError("Dataset is empty.")

    label_map = {
        0: "NEGATIVE",
        1: "POSITIVE",
        "0": "NEGATIVE",
        "1": "POSITIVE",
        "NEGATIVE": "NEGATIVE",
        "POSITIVE": "POSITIVE",
        "negative": "NEGATIVE",
        "positive": "POSITIVE",
    }

    y_true = []
    y_pred = []
    latencies = []
    predictions_log = []

    start_eval_time = time.perf_counter()

    for item in samples:
        text = item["text"]
        raw_lbl = item.get("label_name", item.get("label"))
        true_label = label_map.get(raw_lbl, str(raw_lbl).strip())

        res = predict(text=text, model_id=model_id, precision=precision)
        pred_label = str(res["predicted_label"]).strip()

        y_true.append(true_label)
        y_pred.append(pred_label)
        latencies.append(res["inference_time_ms"])

        predictions_log.append({
            "id": item.get("id"),
            "text": text,
            "true_label": true_label,
            "pred_label": pred_label,
            "correct": true_label.upper() == pred_label.upper(),
            "confidence": res["confidence"],
            "inference_time_ms": res["inference_time_ms"]
        })

    eval_duration = time.perf_counter() - start_eval_time

    # Calculate metrics
    # Normalize labels to uppercase for comparison
    y_true_norm = [y.upper() for y in y_true]
    y_pred_norm = [y.upper() for y in y_pred]

    unique_labels = sorted(list(set(y_true_norm + y_pred_norm)))

    accuracy = float(accuracy_score(y_true_norm, y_pred_norm))
    macro_f1 = float(f1_score(y_true_norm, y_pred_norm, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true_norm, y_pred_norm, average="weighted", zero_division=0))

    cm = confusion_matrix(y_true_norm, y_pred_norm, labels=unique_labels).tolist()

    return {
        "model_id": model_id,
        "precision": precision,
        "dataset": dataset_filename,
        "total_samples": len(samples),
        "accuracy": round(accuracy, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "confusion_matrix": {
            "labels": unique_labels,
            "matrix": cm
        },
        "latency_stats": {
            "median_ms": round(float(np.median(latencies)), 2),
            "mean_ms": round(float(np.mean(latencies)), 2),
            "p95_ms": round(float(np.percentile(latencies, 95)), 2),
            "total_eval_time_seconds": round(eval_duration, 2)
        },
        "predictions": predictions_log
    }


def compare_fp32_vs_int8_evaluation(
    model_id: str,
    dataset_filename: str = "test_sentiment.json"
) -> Dict[str, Any]:
    """
    Run evaluation on both FP32 and INT8 on the identical dataset and compare metrics.
    """
    fp32_res = evaluate_model(model_id, dataset_filename, precision="fp32")
    int8_res = evaluate_model(model_id, dataset_filename, precision="int8")

    accuracy_delta = round(int8_res["accuracy"] - fp32_res["accuracy"], 4)
    macro_f1_delta = round(int8_res["macro_f1"] - fp32_res["macro_f1"], 4)
    latency_delta_pct = round(
        (1.0 - (int8_res["latency_stats"]["median_ms"] / fp32_res["latency_stats"]["median_ms"])) * 100, 2
    ) if fp32_res["latency_stats"]["median_ms"] > 0 else 0.0

    return {
        "model_id": model_id,
        "dataset": dataset_filename,
        "fp32": fp32_res,
        "int8": int8_res,
        "deltas": {
            "accuracy_delta": accuracy_delta,
            "macro_f1_delta": macro_f1_delta,
            "latency_reduction_pct": latency_delta_pct
        }
    }
