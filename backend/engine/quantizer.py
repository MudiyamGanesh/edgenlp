import os
import sys
import time
from pathlib import Path
from typing import Dict, Any, Optional

if sys.platform == "win32":
    try:
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8")
        if hasattr(sys.stderr, "reconfigure"):
            sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

import numpy as np
import json
import onnxruntime.quantization as oq
from transformers import AutoTokenizer

from backend.config import MODELS_CACHE_DIR, MAX_SEQUENCE_LENGTH, DATA_DIR, DEFAULT_SENTIMENT_MODEL


def get_model_slug(model_id: str) -> str:
    """Create a filesystem-friendly directory name from a model ID."""
    return model_id.replace("/", "--").replace(" ", "_").strip()


def get_model_storage_dir(model_id: str) -> Path:
    slug = get_model_slug(model_id)
    model_dir = MODELS_CACHE_DIR / slug
    model_dir.mkdir(parents=True, exist_ok=True)
    return model_dir


def get_model_paths(model_id: str) -> Dict[str, Path]:
    if model_id == "distilbert-sst2-pruned":
        pruned_dir = MODELS_CACHE_DIR / "pruned" / "sparsity_30"
        return {
            "dir": pruned_dir,
            "fp32_onnx": pruned_dir / "model_pruned_fp32.onnx",
            "int8_onnx": pruned_dir / "model_pruned_int8.onnx",
            "static_int8_onnx": pruned_dir / "model_pruned_static_int8.onnx",
            "metadata": pruned_dir / "pruning_metadata.json",
        }
    elif model_id == "bert-tiny-sst2-distilled":
        distilled_dir = MODELS_CACHE_DIR / "distilled"
        return {
            "dir": distilled_dir,
            "fp32_onnx": distilled_dir / "student_fp32.onnx",
            "int8_onnx": distilled_dir / "student_int8.onnx",
            "static_int8_onnx": distilled_dir / "student_static_int8.onnx",
            "metadata": distilled_dir / "distillation_metadata.json",
        }

    model_dir = get_model_storage_dir(model_id)
    return {
        "dir": model_dir,
        "fp32_onnx": model_dir / "model_fp32.onnx",
        "int8_onnx": model_dir / "model_int8.onnx",
        "static_int8_onnx": model_dir / "model_static_int8.onnx",
        "metadata": model_dir / "quantization_meta.json",
    }


def get_file_size_mb(path: Path) -> float:
    if not path.exists():
        return 0.0
    return round(os.path.getsize(path) / (1024 * 1024), 2)


def export_to_onnx(model_id: str, force: bool = False) -> Dict[str, Any]:
    """
    Export a Hugging Face SequenceClassification model to ONNX FP32 format.
    Validates model graph with onnx.checker.
    """
    import torch
    import onnx
    from transformers import AutoModelForSequenceClassification
    paths = get_model_paths(model_id)
    fp32_path = paths["fp32_onnx"]

    if fp32_path.exists() and not force:
        return {
            "model_id": model_id,
            "fp32_path": str(fp32_path),
            "fp32_size_mb": get_file_size_mb(fp32_path),
            "status": "cached",
        }

    start_time = time.perf_counter()

    # Load PyTorch model and tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSequenceClassification.from_pretrained(model_id)
    model.eval()

    # Dummy inputs for tracing
    dummy_text = "EdgeNLP on-device benchmark sample text for graph tracing."
    inputs = tokenizer(
        dummy_text,
        max_length=MAX_SEQUENCE_LENGTH,
        padding="max_length",
        truncation=True,
        return_tensors="pt"
    )

    # Export to ONNX
    torch.onnx.export(
        model,
        (inputs["input_ids"], inputs["attention_mask"]),
        str(fp32_path),
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],
        dynamic_axes={
            "input_ids": {0: "batch_size", 1: "sequence_length"},
            "attention_mask": {0: "batch_size", 1: "sequence_length"},
            "logits": {0: "batch_size"}
        },
        opset_version=14,
        do_constant_folding=True,
        dynamo=False
    )

    export_duration = time.perf_counter() - start_time

    # Validate ONNX graph integrity
    onnx_model = onnx.load(str(fp32_path))
    onnx.checker.check_model(onnx_model)

    fp32_size_mb = get_file_size_mb(fp32_path)

    return {
        "model_id": model_id,
        "fp32_path": str(fp32_path),
        "fp32_size_mb": fp32_size_mb,
        "export_time_seconds": round(export_duration, 3),
        "status": "exported"
    }


def quantize_to_int8(model_id: str, force: bool = False) -> Dict[str, Any]:
    """
    Apply dynamic INT8 quantization to the FP32 ONNX model using ONNX Runtime.
    Measures actual disk sizes and compression ratio.
    """
    import onnx
    paths = get_model_paths(model_id)
    fp32_path = paths["fp32_onnx"]
    int8_path = paths["int8_onnx"]

    # Ensure FP32 ONNX model exists first
    if not fp32_path.exists() or force:
        export_to_onnx(model_id, force=force)

    if int8_path.exists() and not force:
        fp32_size = get_file_size_mb(fp32_path)
        int8_size = get_file_size_mb(int8_path)
        ratio = round(fp32_size / int8_size, 2) if int8_size > 0 else 0.0
        reduction_pct = round((1.0 - (int8_size / fp32_size)) * 100, 2) if fp32_size > 0 else 0.0
        return {
            "model_id": model_id,
            "fp32_path": str(fp32_path),
            "fp32_size_mb": fp32_size,
            "int8_path": str(int8_path),
            "int8_size_mb": int8_size,
            "compression_ratio": ratio,
            "size_reduction_pct": reduction_pct,
            "status": "cached"
        }

    start_time = time.perf_counter()

    # Dynamic INT8 Quantization
    oq.quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        weight_type=oq.QuantType.QInt8
    )

    quantize_duration = time.perf_counter() - start_time

    # Validate quantized model loadability
    onnx_quant_model = onnx.load(str(int8_path))
    onnx.checker.check_model(onnx_quant_model)

    fp32_size = get_file_size_mb(fp32_path)
    int8_size = get_file_size_mb(int8_path)
    ratio = round(fp32_size / int8_size, 2) if int8_size > 0 else 0.0
    reduction_pct = round((1.0 - (int8_size / fp32_size)) * 100, 2) if fp32_size > 0 else 0.0

    return {
        "model_id": model_id,
        "fp32_path": str(fp32_path),
        "fp32_size_mb": fp32_size,
        "int8_path": str(int8_path),
        "int8_size_mb": int8_size,
        "compression_ratio": ratio,
        "size_reduction_pct": reduction_pct,
        "quantization_time_seconds": round(quantize_duration, 3),
        "status": "quantized"
    }


class SST2CalibrationDataReader(oq.CalibrationDataReader):
    """
    Calibration data reader providing real representative training sentences
    from data/sst2_distill_train.json (strictly isolated from validation and test splits).
    """
    def __init__(self, tokenizer, sample_count: int = 100, max_seq_length: int = MAX_SEQUENCE_LENGTH):
        super().__init__()
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length
        self.texts = []

        calib_file = DATA_DIR / "sst2_distill_train.json"
        if calib_file.exists():
            with open(calib_file, "r", encoding="utf-8") as f:
                data = json.load(f)
                self.texts = [s["text"] for s in data.get("samples", [])[:sample_count]]
        else:
            self.texts = [
                "This film is an insightful and compelling study of human emotion.",
                "The plot was predictable and the characters lacked depth.",
                "A truly memorable cinematic experience with outstanding performances.",
                "A disappointing effort that fails to deliver on its promising premise."
            ] * max(1, sample_count // 4)

        self.index = 0
        self.total = len(self.texts)

    def get_next(self) -> Optional[Dict[str, np.ndarray]]:
        if self.index >= self.total:
            return None
        text = self.texts[self.index]
        self.index += 1
        inputs = self.tokenizer(
            text,
            max_length=self.max_seq_length,
            padding="max_length",
            truncation=True,
            return_tensors="np"
        )
        return {
            "input_ids": inputs["input_ids"].astype(np.int64),
            "attention_mask": inputs["attention_mask"].astype(np.int64)
        }


def quantize_to_static_int8(model_id: str, calibration_samples: int = 100, force: bool = False) -> Dict[str, Any]:
    """
    Apply static INT8 quantization (QDQ format) to the FP32 ONNX model using representative calibration data.
    Uses sst2_distill_train.json calibration data (independent from held-out SST-2 validation split).
    """
    import onnx
    paths = get_model_paths(model_id)
    fp32_path = paths["fp32_onnx"]
    static_path = paths["static_int8_onnx"]

    # Ensure FP32 ONNX model exists first
    if not fp32_path.exists() or force:
        export_to_onnx(model_id, force=force)

    if static_path.exists() and not force:
        fp32_size = get_file_size_mb(fp32_path)
        static_size = get_file_size_mb(static_path)
        ratio = round(fp32_size / static_size, 2) if static_size > 0 else 0.0
        reduction_pct = round((1.0 - (static_size / fp32_size)) * 100, 2) if fp32_size > 0 else 0.0
        return {
            "model_id": model_id,
            "fp32_path": str(fp32_path),
            "fp32_size_mb": fp32_size,
            "static_int8_path": str(static_path),
            "static_int8_size_mb": static_size,
            "compression_ratio": ratio,
            "size_reduction_pct": reduction_pct,
            "calibration_samples": calibration_samples,
            "status": "cached"
        }

    start_time = time.perf_counter()

    # Load tokenizer for calibration preprocessing
    tokenizer_id = DEFAULT_SENTIMENT_MODEL if "pruned" in model_id else (
        "prajjwal1/bert-tiny" if "distilled" in model_id or "tiny" in model_id else model_id
    )
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_id)
    reader = SST2CalibrationDataReader(tokenizer, sample_count=calibration_samples)

    # Static INT8 Quantization with QDQ format
    oq.quantize_static(
        model_input=str(fp32_path.resolve()),
        model_output=str(static_path.resolve()),
        calibration_data_reader=reader,
        quant_format=oq.QuantFormat.QDQ,
        per_channel=False,
        weight_type=oq.QuantType.QInt8,
        activation_type=oq.QuantType.QUInt8
    )

    quantize_duration = time.perf_counter() - start_time

    # Validate quantized model loadability
    onnx_quant_model = onnx.load(str(static_path))
    onnx.checker.check_model(onnx_quant_model)

    fp32_size = get_file_size_mb(fp32_path)
    static_size = get_file_size_mb(static_path)
    ratio = round(fp32_size / static_size, 2) if static_size > 0 else 0.0
    reduction_pct = round((1.0 - (static_size / fp32_size)) * 100, 2) if fp32_size > 0 else 0.0

    return {
        "model_id": model_id,
        "fp32_path": str(fp32_path),
        "fp32_size_mb": fp32_size,
        "static_int8_path": str(static_path),
        "static_int8_size_mb": static_size,
        "compression_ratio": ratio,
        "size_reduction_pct": reduction_pct,
        "calibration_samples": calibration_samples,
        "quantization_time_seconds": round(quantize_duration, 3),
        "status": "quantized"
    }
