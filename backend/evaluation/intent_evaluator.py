import json
import time
from pathlib import Path
from typing import List, Dict, Any, Optional
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report

from backend.config import DATA_DIR, RESULTS_DIR
from backend.engine.intent_matcher import intent_matcher, IntentCandidate


def load_intent_eval_dataset(filename: str = "intent_matching_eval.json") -> List[Dict[str, Any]]:
    path = DATA_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Intent evaluation dataset not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_candidates_from_file(filename: str = "default_candidates.json") -> List[IntentCandidate]:
    path = DATA_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Candidates file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return [IntentCandidate(id=item["id"], name=item["name"], description=item["description"]) for item in data]


def evaluate_threshold_on_split(
    samples: List[Dict[str, Any]],
    candidates: List[IntentCandidate],
    threshold: float
) -> Dict[str, Any]:
    """
    Evaluate intent matching on a specified split at a specific similarity threshold.
    Treats '__unmatched__' as an explicit abstention class.
    """
    y_true = []
    y_pred = []
    top1_forced_correct = 0
    in_domain_total = 0
    predictions_log = []

    for item in samples:
        text = item["text"]
        true_label = item["expected_intent"]
        y_true.append(true_label)

        match_res = intent_matcher.match(text, candidates, threshold=threshold)
        top_cand = match_res["top_candidate"]
        top_score = top_cand["similarity_score"] if top_cand else 0.0

        if true_label != "__unmatched__":
            in_domain_total += 1
            if top_cand and top_cand["id"] == true_label:
                top1_forced_correct += 1

        if match_res["matched"] and match_res["best_match"]:
            pred_label = match_res["best_match"]["id"]
        else:
            pred_label = "__unmatched__"

        y_pred.append(pred_label)

        predictions_log.append({
            "id": item["id"],
            "text": text,
            "true_label": true_label,
            "pred_label": pred_label,
            "top_similarity": top_score,
            "meets_threshold": bool(top_score >= threshold),
            "correct": bool(true_label == pred_label)
        })

    # Metrics
    total = len(samples)
    labels = sorted(list(set(y_true + y_pred)))
    accuracy = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

    # Forced top-1 accuracy on in-domain queries (ignoring threshold)
    forced_top1_acc = round(top1_forced_correct / in_domain_total, 4) if in_domain_total > 0 else 0.0

    # Abstention metrics
    abstained_count = sum(1 for p in y_pred if p == "__unmatched__")
    matched_count = total - abstained_count
    coverage = round(matched_count / total, 4)
    abstention_rate = round(abstained_count / total, 4)

    # Matched accuracy (accuracy among samples that were not abstained)
    matched_correct = sum(1 for yt, yp in zip(y_true, y_pred) if yp != "__unmatched__" and yt == yp)
    matched_accuracy = round(matched_correct / matched_count, 4) if matched_count > 0 else 0.0

    # Out of scope handling: correct rejections
    oos_total = sum(1 for yt in y_true if yt == "__unmatched__")
    oos_correctly_rejected = sum(1 for yt, yp in zip(y_true, y_pred) if yt == "__unmatched__" and yp == "__unmatched__")
    oos_rejection_rate = round(oos_correctly_rejected / oos_total, 4) if oos_total > 0 else 1.0

    return {
        "threshold": threshold,
        "sample_count": total,
        "accuracy": round(accuracy, 4),
        "macro_f1": round(macro_f1, 4),
        "forced_top1_in_domain_accuracy": forced_top1_acc,
        "coverage": coverage,
        "matched_accuracy": matched_accuracy,
        "abstention_rate": abstention_rate,
        "out_of_scope_rejection_rate": oos_rejection_rate,
        "labels": labels,
        "predictions": predictions_log
    }


def run_intent_threshold_tuning_and_test(
    candidate_filename: str = "default_candidates.json",
    dataset_filename: str = "intent_matching_eval.json",
    candidate_thresholds: Optional[List[float]] = None
) -> Dict[str, Any]:
    """
    Evaluates multiple similarity thresholds on the validation split ONLY.
    Selects the optimal threshold on validation data.
    Then evaluates that chosen threshold on the untouched test split.
    """
    if candidate_thresholds is None:
        candidate_thresholds = [0.30, 0.40, 0.45, 0.50, 0.55, 0.60, 0.70]

    all_data = load_intent_eval_dataset(dataset_filename)
    candidates = load_candidates_from_file(candidate_filename)

    val_samples = [item for item in all_data if item.get("split") == "validation"]
    test_samples = [item for item in all_data if item.get("split") == "test"]

    # 1. Sweep thresholds on VALIDATION split only
    val_results = []
    best_threshold = 0.50
    best_val_f1 = -1.0

    for thresh in candidate_thresholds:
        res = evaluate_threshold_on_split(val_samples, candidates, threshold=thresh)
        val_results.append({
            "threshold": thresh,
            "accuracy": res["accuracy"],
            "macro_f1": res["macro_f1"],
            "coverage": res["coverage"],
            "matched_accuracy": res["matched_accuracy"],
            "abstention_rate": res["abstention_rate"],
            "oos_rejection_rate": res["out_of_scope_rejection_rate"]
        })
        # Select threshold maximizing Macro-F1 on validation data
        if res["macro_f1"] > best_val_f1:
            best_val_f1 = res["macro_f1"]
            best_threshold = thresh

    # 2. Evaluate the chosen threshold on the UNTOUCHED TEST split
    final_test_eval = evaluate_threshold_on_split(test_samples, candidates, threshold=best_threshold)

    # Also evaluate default 0.50 on test split if different
    default_test_eval = evaluate_threshold_on_split(test_samples, candidates, threshold=0.50)

    report = {
        "model_id": intent_matcher.model_id,
        "validation_samples_count": len(val_samples),
        "test_samples_count": len(test_samples),
        "threshold_sweep_validation": val_results,
        "selected_threshold_from_validation": best_threshold,
        "selected_threshold_val_f1": round(best_val_f1, 4),
        "test_evaluation_at_selected_threshold": {
            "threshold": best_threshold,
            "accuracy": final_test_eval["accuracy"],
            "macro_f1": final_test_eval["macro_f1"],
            "coverage": final_test_eval["coverage"],
            "matched_accuracy": final_test_eval["matched_accuracy"],
            "abstention_rate": final_test_eval["abstention_rate"],
            "out_of_scope_rejection_rate": final_test_eval["out_of_scope_rejection_rate"],
            "forced_top1_in_domain_accuracy": final_test_eval["forced_top1_in_domain_accuracy"],
            "predictions": final_test_eval["predictions"]
        },
        "test_evaluation_at_default_threshold": {
            "threshold": 0.50,
            "accuracy": default_test_eval["accuracy"],
            "macro_f1": default_test_eval["macro_f1"],
            "coverage": default_test_eval["coverage"],
            "matched_accuracy": default_test_eval["matched_accuracy"],
            "abstention_rate": default_test_eval["abstention_rate"],
            "out_of_scope_rejection_rate": default_test_eval["out_of_scope_rejection_rate"]
        }
    }

    # Persist results
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_file = RESULTS_DIR / "intent_matcher_evaluation.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return report
