"""Comprehensive Empirical Evaluation of Sentiment Models on Full Official SST-2 Validation Split (1,821 samples).

Experiment ID: EXP-REQ-01
Evaluates:
1. DistilBERT SST-2 Teacher (FP32)
2. DistilBERT SST-2 Teacher (Dynamic INT8)
3. DistilBERT SST-2 Pruned 30% (FP32)
4. DistilBERT SST-2 Pruned 30% (Dynamic INT8)
5. BERT-Tiny SST-2 Distilled Student (FP32)
6. BERT-Tiny SST-2 Distilled Student (Dynamic INT8)

Outputs:
- results/eval_sentiment_full.json
- results/eval_sentiment_full.csv
- results/eval_sentiment_predictions.csv
- results/eval_sentiment_metrics.json
"""

import os
import sys
import json
import time
import math
import csv
import platform
import psutil
from pathlib import Path
from typing import Dict, Any, List, Tuple
import numpy as np
import scipy.stats as stats
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
    classification_report
)
import onnxruntime as ort
from transformers import AutoTokenizer

from backend.config import PROJECT_ROOT, DATA_DIR, RESULTS_DIR, ONNX_THREADS
from backend.engine.quantizer import get_model_paths, get_file_size_mb
from backend.engine.inference import session_manager, softmax


def compute_wilson_score_interval(k: int, n: int, confidence: float = 0.95) -> Tuple[float, float]:
    """Calculate the Wilson score confidence interval for a binomial proportion."""
    if n == 0:
        return 0.0, 0.0
    z = stats.norm.ppf(1 - (1 - confidence) / 2)
    p_hat = k / n
    denominator = 1 + (z ** 2) / n
    center = (p_hat + (z ** 2) / (2 * n)) / denominator
    half_width = (z * math.sqrt((p_hat * (1 - p_hat) / n) + (z ** 2) / (4 * (n ** 2)))) / denominator
    lower = max(0.0, center - half_width)
    upper = min(1.0, center + half_width)
    return round(float(lower), 4), round(float(upper), 4)


def compute_mcnemar_test(y_true: List[str], preds_a: List[str], preds_b: List[str]) -> Dict[str, Any]:
    """Compute McNemar's paired test comparing accuracy between two models on identical samples."""
    n00 = 0  # both correct
    n01 = 0  # a correct, b wrong
    n10 = 0  # a wrong, b correct
    n11 = 0  # both wrong

    for yt, pa, pb in zip(y_true, preds_a, preds_b):
        a_correct = (pa == yt)
        b_correct = (pb == yt)
        if a_correct and b_correct:
            n00 += 1
        elif a_correct and not b_correct:
            n01 += 1
        elif not a_correct and b_correct:
            n10 += 1
        else:
            n11 += 1

    discordant = n01 + n10
    if discordant == 0:
        stat = 0.0
        p_val = 1.0
    else:
        # Continuity-corrected McNemar test statistic
        stat = ((abs(n01 - n10) - 1.0) ** 2) / discordant
        p_val = float(stats.chi2.sf(stat, df=1))

    return {
        "contingency_table": {
            "both_correct": n00,
            "model_a_only_correct": n01,
            "model_b_only_correct": n10,
            "both_wrong": n11,
            "total_discordant": discordant
        },
        "mcnemar_statistic": round(float(stat), 4),
        "p_value": round(float(p_val), 6),
        "statistically_significant_at_005": bool(p_val < 0.05)
    }


def load_full_sst2_dataset() -> List[Dict[str, Any]]:
    dataset_path = DATA_DIR / "test_sentiment_full.json"
    if not dataset_path.exists():
        raise FileNotFoundError(f"Full SST-2 dataset not found at {dataset_path}")
    with open(dataset_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    samples = data["samples"] if isinstance(data, dict) and "samples" in data else data
    return samples


def run_full_sst2_evaluation() -> Dict[str, Any]:
    print("=== EXP-REQ-01: Full Official SST-2 Validation Evaluation (1821 samples) ===")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    samples = load_full_sst2_dataset()
    expected_count = 1821
    actual_count = len(samples)
    print(f"Loaded {actual_count} samples (expected: {expected_count}).")
    assert actual_count == expected_count, f"Sample count mismatch: {actual_count} != {expected_count}"

    y_true = []
    label_map = {0: "NEGATIVE", 1: "POSITIVE", "0": "NEGATIVE", "1": "POSITIVE", "NEGATIVE": "NEGATIVE", "POSITIVE": "POSITIVE"}
    for s in samples:
        raw_lbl = s.get("label_name", s.get("label"))
        y_true.append(label_map[raw_lbl])

    class_counts = {"NEGATIVE": y_true.count("NEGATIVE"), "POSITIVE": y_true.count("POSITIVE")}
    print(f"Class distribution: {class_counts}")

    model_configs = [
        {
            "variant_id": "teacher_fp32",
            "name": "DistilBERT SST-2 Teacher (FP32)",
            "model_id": "distilbert/distilbert-base-uncased-finetuned-sst-2-english",
            "precision": "fp32",
            "parameters": 66_955_010
        },
        {
            "variant_id": "teacher_int8",
            "name": "DistilBERT SST-2 Teacher (Dynamic INT8)",
            "model_id": "distilbert/distilbert-base-uncased-finetuned-sst-2-english",
            "precision": "int8",
            "parameters": 66_955_010
        },
        {
            "variant_id": "pruned_fp32",
            "name": "DistilBERT SST-2 Pruned 30% (FP32)",
            "model_id": "distilbert-sst2-pruned",
            "precision": "fp32",
            "parameters": 66_955_010
        },
        {
            "variant_id": "pruned_int8",
            "name": "DistilBERT SST-2 Pruned 30% (Dynamic INT8)",
            "model_id": "distilbert-sst2-pruned",
            "precision": "int8",
            "parameters": 66_955_010
        },
        {
            "variant_id": "student_fp32",
            "name": "BERT-Tiny SST-2 Distilled Student (FP32)",
            "model_id": "bert-tiny-sst2-distilled",
            "precision": "fp32",
            "parameters": 4_386_178
        },
        {
            "variant_id": "student_int8",
            "name": "BERT-Tiny SST-2 Distilled Student (Dynamic INT8)",
            "model_id": "bert-tiny-sst2-distilled",
            "precision": "int8",
            "parameters": 4_386_178
        }
    ]

    all_variant_results = {}
    all_predictions = {}
    all_latencies = {}
    all_tokenization_latencies = {}
    model_sizes = {}

    for cfg in model_configs:
        v_id = cfg["variant_id"]
        m_id = cfg["model_id"]
        prec = cfg["precision"]
        print(f"\n--- Evaluating {cfg['name']} ({v_id}) ---")

        paths = get_model_paths(m_id)
        onnx_file = paths["int8_onnx"] if prec == "int8" else paths["fp32_onnx"]
        size_mb = get_file_size_mb(onnx_file)
        model_sizes[v_id] = size_mb

        tokenizer = session_manager.get_tokenizer(m_id)
        session = session_manager.get_ort_session(m_id, prec)

        # Warm-up (10 runs)
        for i in range(10):
            w_text = samples[i]["text"]
            w_tok = tokenizer(w_text, max_length=128, truncation=True, padding=True, return_tensors="np")
            session.run(None, {"input_ids": w_tok["input_ids"], "attention_mask": w_tok["attention_mask"]})

        v_preds = []
        v_confs = []
        pure_inf_times = []
        tok_times = []

        start_eval_wall = time.perf_counter()

        for s in samples:
            text = s["text"]
            # Tokenization timing
            t_tok_start = time.perf_counter()
            inputs = tokenizer(text, max_length=128, truncation=True, padding=True, return_tensors="np")
            tok_ms = (time.perf_counter() - t_tok_start) * 1000.0

            # Pure inference timing
            t_inf_start = time.perf_counter()
            outputs = session.run(None, {
                "input_ids": inputs["input_ids"],
                "attention_mask": inputs["attention_mask"]
            })
            inf_ms = (time.perf_counter() - t_inf_start) * 1000.0

            logits = outputs[0].squeeze(0)
            probs = softmax(logits)
            pred_idx = int(np.argmax(probs))
            pred_label = "NEGATIVE" if pred_idx == 0 else "POSITIVE"
            conf = float(probs[pred_idx])

            v_preds.append(pred_label)
            v_confs.append(round(conf, 4))
            pure_inf_times.append(inf_ms)
            tok_times.append(tok_ms)

        total_wall_sec = time.perf_counter() - start_eval_wall

        # Compute metrics
        acc = float(accuracy_score(y_true, v_preds))
        correct_count = sum(1 for yt, yp in zip(y_true, v_preds) if yt == yp)
        ci_low, ci_high = compute_wilson_score_interval(correct_count, actual_count, confidence=0.95)
        macro_f1 = float(f1_score(y_true, v_preds, average="macro", zero_division=0))
        prec_macro = float(precision_score(y_true, v_preds, average="macro", zero_division=0))
        rec_macro = float(recall_score(y_true, v_preds, average="macro", zero_division=0))

        # Per-class metrics
        prec_neg = float(precision_score(y_true, v_preds, pos_label="NEGATIVE", zero_division=0))
        rec_neg = float(recall_score(y_true, v_preds, pos_label="NEGATIVE", zero_division=0))
        f1_neg = float(f1_score(y_true, v_preds, pos_label="NEGATIVE", zero_division=0))

        prec_pos = float(precision_score(y_true, v_preds, pos_label="POSITIVE", zero_division=0))
        rec_pos = float(recall_score(y_true, v_preds, pos_label="POSITIVE", zero_division=0))
        f1_pos = float(f1_score(y_true, v_preds, pos_label="POSITIVE", zero_division=0))

        cm = confusion_matrix(y_true, v_preds, labels=["NEGATIVE", "POSITIVE"]).tolist()

        # Latency statistics
        arr_inf = np.array(pure_inf_times)
        arr_tok = np.array(tok_times)

        latency_metrics = {
            "median_ms": round(float(np.median(arr_inf)), 2),
            "mean_ms": round(float(np.mean(arr_inf)), 2),
            "p95_ms": round(float(np.percentile(arr_inf, 95)), 2),
            "p99_ms": round(float(np.percentile(arr_inf, 99)), 2),
            "min_ms": round(float(np.min(arr_inf)), 2),
            "max_ms": round(float(np.max(arr_inf)), 2),
            "std_ms": round(float(np.std(arr_inf)), 2),
            "tokenization_median_ms": round(float(np.median(arr_tok)), 2),
            "tokenization_mean_ms": round(float(np.mean(arr_tok)), 2),
            "total_evaluation_wall_seconds": round(total_wall_sec, 2),
            "throughput_samples_per_sec": round(actual_count / total_wall_sec, 2)
        }

        variant_summary = {
            "variant_id": v_id,
            "name": cfg["name"],
            "model_id": m_id,
            "precision": prec,
            "parameters": cfg["parameters"],
            "model_size_mb": size_mb,
            "sample_count": actual_count,
            "correct_count": correct_count,
            "accuracy": round(acc, 4),
            "accuracy_95_ci": [ci_low, ci_high],
            "macro_f1": round(macro_f1, 4),
            "macro_precision": round(prec_macro, 4),
            "macro_recall": round(rec_macro, 4),
            "per_class": {
                "NEGATIVE": {"precision": round(prec_neg, 4), "recall": round(rec_neg, 4), "f1": round(f1_neg, 4), "support": class_counts["NEGATIVE"]},
                "POSITIVE": {"precision": round(prec_pos, 4), "recall": round(rec_pos, 4), "f1": round(f1_pos, 4), "support": class_counts["POSITIVE"]}
            },
            "confusion_matrix": {
                "labels": ["NEGATIVE", "POSITIVE"],
                "matrix": cm
            },
            "latency": latency_metrics
        }

        all_variant_results[v_id] = variant_summary
        all_predictions[v_id] = v_preds
        all_latencies[v_id] = pure_inf_times
        all_tokenization_latencies[v_id] = tok_times

        print(f"Results for {v_id}: Accuracy={acc*100:.2f}% (95% CI: [{ci_low*100:.2f}%, {ci_high*100:.2f}%]), Macro-F1={macro_f1:.4f}, Median Latency={latency_metrics['median_ms']} ms")

    # Agreement rates and Paired Statistical Tests
    print("\n--- Computing Agreement and Paired McNemar Tests ---")
    paired_comparisons = {}

    # 1. Teacher FP32 vs Teacher INT8
    teacher_matches = sum(1 for a, b in zip(all_predictions["teacher_fp32"], all_predictions["teacher_int8"]) if a == b)
    teacher_mcnemar = compute_mcnemar_test(y_true, all_predictions["teacher_fp32"], all_predictions["teacher_int8"])
    paired_comparisons["teacher_fp32_vs_int8"] = {
        "agreement_count": teacher_matches,
        "agreement_pct": round((teacher_matches / actual_count) * 100, 2),
        "accuracy_delta_pp": round((all_variant_results["teacher_int8"]["accuracy"] - all_variant_results["teacher_fp32"]["accuracy"]) * 100, 2),
        "mcnemar_test": teacher_mcnemar
    }

    # 2. Pruned FP32 vs Pruned INT8
    pruned_matches = sum(1 for a, b in zip(all_predictions["pruned_fp32"], all_predictions["pruned_int8"]) if a == b)
    pruned_mcnemar = compute_mcnemar_test(y_true, all_predictions["pruned_fp32"], all_predictions["pruned_int8"])
    paired_comparisons["pruned_fp32_vs_int8"] = {
        "agreement_count": pruned_matches,
        "agreement_pct": round((pruned_matches / actual_count) * 100, 2),
        "accuracy_delta_pp": round((all_variant_results["pruned_int8"]["accuracy"] - all_variant_results["pruned_fp32"]["accuracy"]) * 100, 2),
        "mcnemar_test": pruned_mcnemar
    }

    # 3. Student FP32 vs Student INT8
    student_matches = sum(1 for a, b in zip(all_predictions["student_fp32"], all_predictions["student_int8"]) if a == b)
    student_mcnemar = compute_mcnemar_test(y_true, all_predictions["student_fp32"], all_predictions["student_int8"])
    paired_comparisons["student_fp32_vs_int8"] = {
        "agreement_count": student_matches,
        "agreement_pct": round((student_matches / actual_count) * 100, 2),
        "accuracy_delta_pp": round((all_variant_results["student_int8"]["accuracy"] - all_variant_results["student_fp32"]["accuracy"]) * 100, 2),
        "mcnemar_test": student_mcnemar
    }

    # 4. Teacher FP32 vs Student INT8 (Distillation Agreement)
    distill_matches = sum(1 for a, b in zip(all_predictions["teacher_fp32"], all_predictions["student_int8"]) if a == b)
    distill_mcnemar = compute_mcnemar_test(y_true, all_predictions["teacher_fp32"], all_predictions["student_int8"])
    paired_comparisons["teacher_fp32_vs_student_int8"] = {
        "agreement_count": distill_matches,
        "agreement_pct": round((distill_matches / actual_count) * 100, 2),
        "accuracy_delta_pp": round((all_variant_results["student_int8"]["accuracy"] - all_variant_results["teacher_fp32"]["accuracy"]) * 100, 2),
        "mcnemar_test": distill_mcnemar
    }

    # Assemble comprehensive report
    mem = psutil.virtual_memory()
    report = {
        "experiment_id": "EXP-REQ-01",
        "experiment_title": "Full SST-2 Validation Split Empirical Evaluation",
        "evaluation_timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "dataset_metadata": {
            "name": "Stanford Sentiment Treebank v2 (SST-2) Official Validation Split",
            "file": "data/test_sentiment_full.json",
            "total_samples": actual_count,
            "class_distribution": class_counts
        },
        "hardware_environment": {
            "os": f"{platform.system()} {platform.release()} (Build {platform.version()})",
            "processor": platform.processor(),
            "physical_cores": psutil.cpu_count(logical=False),
            "logical_cores": psutil.cpu_count(logical=True),
            "ram_total_gb": round(mem.total / (1024 ** 3), 2),
            "onnx_threads": ONNX_THREADS,
            "execution_provider": "CPUExecutionProvider"
        },
        "software_versions": {
            "python": platform.python_version(),
            "onnxruntime": ort.__version__,
            "numpy": np.__version__,
            "scipy": stats.__package__
        },
        "variants": all_variant_results,
        "paired_comparisons": paired_comparisons
    }

    # 1. Save results/eval_sentiment_full.json
    full_json_path = RESULTS_DIR / "eval_sentiment_full.json"
    with open(full_json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Saved: {full_json_path}")

    # 2. Save results/eval_sentiment_metrics.json (concise metrics dictionary)
    metrics_only = {
        "experiment_id": "EXP-REQ-01",
        "sample_count": actual_count,
        "variants": {
            v_id: {
                "name": d["name"],
                "parameters": d["parameters"],
                "size_mb": d["model_size_mb"],
                "accuracy": d["accuracy"],
                "accuracy_95_ci": d["accuracy_95_ci"],
                "macro_f1": d["macro_f1"],
                "confusion_matrix": d["confusion_matrix"]["matrix"],
                "median_latency_ms": d["latency"]["median_ms"],
                "p95_latency_ms": d["latency"]["p95_ms"]
            }
            for v_id, d in all_variant_results.items()
        },
        "paired_agreement_pct": {
            k: v["agreement_pct"] for k, v in paired_comparisons.items()
        }
    }
    metrics_json_path = RESULTS_DIR / "eval_sentiment_metrics.json"
    with open(metrics_json_path, "w", encoding="utf-8") as f:
        json.dump(metrics_only, f, indent=2)
    print(f"Saved: {metrics_json_path}")

    # 3. Save results/eval_sentiment_full.csv
    csv_path = RESULTS_DIR / "eval_sentiment_full.csv"
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "variant_id",
            "name",
            "parameters",
            "size_mb",
            "accuracy",
            "ci_95_low",
            "ci_95_high",
            "macro_f1",
            "prec_neg",
            "rec_neg",
            "f1_neg",
            "prec_pos",
            "rec_pos",
            "f1_pos",
            "median_latency_ms",
            "p95_latency_ms",
            "tokenization_median_ms"
        ])
        for v_id, d in all_variant_results.items():
            writer.writerow([
                v_id,
                d["name"],
                d["parameters"],
                d["model_size_mb"],
                d["accuracy"],
                d["accuracy_95_ci"][0],
                d["accuracy_95_ci"][1],
                d["macro_f1"],
                d["per_class"]["NEGATIVE"]["precision"],
                d["per_class"]["NEGATIVE"]["recall"],
                d["per_class"]["NEGATIVE"]["f1"],
                d["per_class"]["POSITIVE"]["precision"],
                d["per_class"]["POSITIVE"]["recall"],
                d["per_class"]["POSITIVE"]["f1"],
                d["latency"]["median_ms"],
                d["latency"]["p95_ms"],
                d["latency"]["tokenization_median_ms"]
            ])
    print(f"Saved: {csv_path}")

    # 4. Save results/eval_sentiment_predictions.csv
    preds_csv_path = RESULTS_DIR / "eval_sentiment_predictions.csv"
    with open(preds_csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        header = ["sample_id", "text", "true_label"]
        for cfg in model_configs:
            header.extend([
                f"{cfg['variant_id']}_pred",
                f"{cfg['variant_id']}_correct",
                f"{cfg['variant_id']}_latency_ms"
            ])
        writer.writerow(header)

        for i, s in enumerate(samples):
            s_id = s.get("id", f"sst2_{i:04d}")
            text = s["text"]
            yt = y_true[i]
            row = [s_id, text, yt]
            for cfg in model_configs:
                v_id = cfg["variant_id"]
                p_label = all_predictions[v_id][i]
                p_corr = int(p_label == yt)
                p_lat = round(all_latencies[v_id][i], 2)
                row.extend([p_label, p_corr, p_lat])
            writer.writerow(row)
    print(f"Saved: {preds_csv_path}")

    print("\n=== EXP-REQ-01 Execution Finished Successfully ===")
    return report


if __name__ == "__main__":
    run_full_sst2_evaluation()
