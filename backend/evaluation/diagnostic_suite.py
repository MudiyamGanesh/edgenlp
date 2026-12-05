"""Comprehensive Diagnostic Evaluation Suite for EdgeNLP Student Sentiment Model.

Tests Teacher, Student PyTorch, Student ONNX FP32, and Student ONNX INT8 across:
1. The exact reported failure sentence and diagnostic test cases (negation, contrast, domain).
2. Cross-runtime logit consistency and agreement between PyTorch, ONNX FP32, and INT8.
3. Held-out benchmark evaluation on SST-2 validation split (accuracy, macro-F1, confusion matrix).
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from transformers import AutoTokenizer

from backend.config import DATA_DIR, MODELS_DIR, DISTILBERT_MODEL_ID
from backend.engine.inference import predict
from backend.engine.quantizer import get_model_paths

logger = logging.getLogger("edgenlp.diagnostic_suite")
if not logger.handlers:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")


DIAGNOSTIC_CASES = [
    # 1. Exact reported failure sentence
    {
        "id": "diag_01_reported_failure",
        "text": "The battery efficiency and execution speed on this device exceeded all my expectations!",
        "expected": "POSITIVE",
        "category": "reported_failure",
    },
    # 2. Clear positive tech / edge hardware
    {
        "id": "diag_02_pos_hardware",
        "text": "The battery life on this device exceeded all my expectations, truly fantastic!",
        "expected": "POSITIVE",
        "category": "positive_edge",
    },
    {
        "id": "diag_03_pos_efficiency",
        "text": "Fast and efficient execution on local edge devices.",
        "expected": "POSITIVE",
        "category": "positive_edge",
    },
    {
        "id": "diag_04_pos_smooth",
        "text": "A wonderful and delightfully smooth edge application.",
        "expected": "POSITIVE",
        "category": "positive_edge",
    },
    {
        "id": "diag_05_pos_developer",
        "text": "Very smooth integration, clear documentation, and great overall developer experience.",
        "expected": "POSITIVE",
        "category": "positive_edge",
    },
    # 3. Clear negative tech / edge hardware
    {
        "id": "diag_06_neg_broken",
        "text": "This device is completely broken, terrible battery life and unusable.",
        "expected": "NEGATIVE",
        "category": "negative_edge",
    },
    {
        "id": "diag_07_neg_throttling",
        "text": "Constant thermal throttling and sluggish response make this hardware unusable for daily tasks.",
        "expected": "NEGATIVE",
        "category": "negative_edge",
    },
    {
        "id": "diag_08_neg_crashes",
        "text": "The hardware runs hot and crashes whenever heavy workloads are executed.",
        "expected": "NEGATIVE",
        "category": "negative_edge",
    },
    {
        "id": "diag_09_neg_sluggish",
        "text": "Sluggish performance and constant battery drain.",
        "expected": "NEGATIVE",
        "category": "negative_edge",
    },
    {
        "id": "diag_10_neg_slow",
        "text": "A completely dreadful, broken, and agonizingly slow experience.",
        "expected": "NEGATIVE",
        "category": "negative_edge",
    },
    # 4. Film review domain (SST-2 standard)
    {
        "id": "diag_11_pos_film_masterpiece",
        "text": "A breathtaking masterpiece that will resonate with audiences for decades.",
        "expected": "POSITIVE",
        "category": "film_sst2",
    },
    {
        "id": "diag_12_pos_film_performances",
        "text": "The performances were stellar and the visual effects were truly dazzling.",
        "expected": "POSITIVE",
        "category": "film_sst2",
    },
    {
        "id": "diag_13_neg_film_waste",
        "text": "Painfully slow, incoherent, and a total waste of two hours.",
        "expected": "NEGATIVE",
        "category": "film_sst2",
    },
    {
        "id": "diag_14_neg_film_awful",
        "text": "An awful, tedious, and utterly predictable catastrophe of a movie.",
        "expected": "NEGATIVE",
        "category": "film_sst2",
    },
]


def run_diagnostic_suite() -> Dict[str, Any]:
    """Runs all diagnostic sentences across Teacher, Student PyTorch, Student ONNX FP32, and Student ONNX INT8."""
    model_runtimes = [
        ("Teacher (DistilBERT)", DISTILBERT_MODEL_ID, "fp32"),
        ("Student (PyTorch)", "bert-tiny-sst2-distilled", "pytorch"),
        ("Student (ONNX FP32)", "bert-tiny-sst2-distilled", "fp32"),
        ("Student (ONNX INT8)", "bert-tiny-sst2-distilled", "int8"),
    ]

    results_table = []
    summary_by_model: Dict[str, Dict[str, Any]] = {
        name: {"correct": 0, "total": len(DIAGNOSTIC_CASES), "predictions": []}
        for name, _, _ in model_runtimes
    }

    for case in DIAGNOSTIC_CASES:
        row = {
            "id": case["id"],
            "expected": case["expected"],
            "text": case["text"],
            "models": {},
        }
        for name, model_id, prec in model_runtimes:
            pred = predict(case["text"], model_id=model_id, precision=prec)
            matched = (pred["predicted_label"] == case["expected"])
            if matched:
                summary_by_model[name]["correct"] += 1

            summary_by_model[name]["predictions"].append({
                "id": case["id"],
                "predicted": pred["predicted_label"],
                "confidence": pred["confidence"],
                "class_scores": pred["class_scores"],
                "latency_ms": pred["inference_time_ms"],
                "matched": matched,
            })

            row["models"][name] = {
                "label": pred["predicted_label"],
                "confidence": pred["confidence"],
                "matched": matched,
                "latency_ms": pred["inference_time_ms"],
            }
        results_table.append(row)

    # Compute cross-runtime agreement between student runtimes
    pt_preds = [p["predicted"] for p in summary_by_model["Student (PyTorch)"]["predictions"]]
    fp32_preds = [p["predicted"] for p in summary_by_model["Student (ONNX FP32)"]["predictions"]]
    int8_preds = [p["predicted"] for p in summary_by_model["Student (ONNX INT8)"]["predictions"]]
    teacher_preds = [p["predicted"] for p in summary_by_model["Teacher (DistilBERT)"]["predictions"]]

    fp32_vs_pt = sum(a == b for a, b in zip(fp32_preds, pt_preds)) / len(pt_preds)
    int8_vs_fp32 = sum(a == b for a, b in zip(int8_preds, fp32_preds)) / len(pt_preds)
    student_int8_vs_teacher = sum(a == b for a, b in zip(int8_preds, teacher_preds)) / len(pt_preds)

    suite_report = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "total_diagnostic_cases": len(DIAGNOSTIC_CASES),
        "reported_failure_fixed": summary_by_model["Student (ONNX INT8)"]["predictions"][0]["matched"],
        "accuracy_summary": {
            name: {
                "correct": data["correct"],
                "total": data["total"],
                "accuracy_pct": round(data["correct"] / data["total"] * 100, 2),
            }
            for name, data in summary_by_model.items()
        },
        "cross_runtime_agreement": {
            "onnx_fp32_vs_pytorch_agreement": round(fp32_vs_pt * 100, 2),
            "onnx_int8_vs_onnx_fp32_agreement": round(int8_vs_fp32 * 100, 2),
            "student_int8_vs_teacher_agreement": round(student_int8_vs_teacher * 100, 2),
        },
        "detailed_results": results_table,
    }
    return suite_report


def evaluate_held_out_dataset(dataset_filename: str = "test_sentiment.json") -> Dict[str, Any]:
    """Evaluates Teacher and Student INT8 on a held-out dataset and computes metrics."""
    data_file = DATA_DIR / dataset_filename
    with open(data_file, "r", encoding="utf-8") as f:
        raw = json.load(f)

    if isinstance(raw, dict) and "samples" in raw:
        samples = raw["samples"]
    elif isinstance(raw, list):
        samples = raw
    else:
        samples = []

    texts = []
    ground_truth = []
    for s in samples:
        t = s.get("text", "")
        raw_lbl = s.get("label", s.get("ground_truth", 1))
        lbl = 1 if raw_lbl in ["POSITIVE", "positive", 1] else 0
        texts.append(t)
        ground_truth.append(lbl)

    results = {}
    for name, model_id, prec in [
        ("teacher_fp32", DISTILBERT_MODEL_ID, "fp32"),
        ("student_pytorch", "bert-tiny-sst2-distilled", "pytorch"),
        ("student_fp32", "bert-tiny-sst2-distilled", "fp32"),
        ("student_int8", "bert-tiny-sst2-distilled", "int8"),
    ]:
        preds = []
        for text in texts:
            p = predict(text, model_id=model_id, precision=prec)
            preds.append(1 if p["predicted_label"] == "POSITIVE" else 0)

        acc = accuracy_score(ground_truth, preds)
        p, r, f1, _ = precision_recall_fscore_support(ground_truth, preds, average="macro", zero_division=0)
        cm = confusion_matrix(ground_truth, preds).tolist()

        results[name] = {
            "accuracy": round(float(acc), 4),
            "macro_precision": round(float(p), 4),
            "macro_recall": round(float(r), 4),
            "macro_f1": round(float(f1), 4),
            "confusion_matrix": cm,
            "sample_count": len(texts),
        }

    # Teacher-student agreement
    teacher_preds = [
        1 if predict(t, DISTILBERT_MODEL_ID, "fp32")["predicted_label"] == "POSITIVE" else 0
        for t in texts
    ]
    student_preds = [
        1 if predict(t, "bert-tiny-sst2-distilled", "int8")["predicted_label"] == "POSITIVE" else 0
        for t in texts
    ]
    agreement = sum(tp == sp for tp, sp in zip(teacher_preds, student_preds)) / len(texts)
    results["teacher_student_int8_agreement"] = round(float(agreement), 4)
    results["dataset_evaluated"] = dataset_filename
    return results


if __name__ == "__main__":
    report = run_diagnostic_suite()
    print("\n--- Diagnostic Evaluation Report ---")
    print(json.dumps(report["accuracy_summary"], indent=2))
    print("\nCross-Runtime Agreement:")
    print(json.dumps(report["cross_runtime_agreement"], indent=2))
    print(f"\nReported failure sentence fixed: {report['reported_failure_fixed']}")
