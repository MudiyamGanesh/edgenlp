import os
import gzip
import json
import time
import copy
from pathlib import Path
from typing import Dict, Any, Tuple, Optional

import torch
import torch.nn as nn
import torch.nn.utils.prune as prune
from transformers import AutoModelForSequenceClassification, AutoTokenizer
import onnxruntime as ort
from onnxruntime.quantization import quantize_dynamic, QuantType

from backend.config import (
    DEFAULT_SENTIMENT_MODEL,
    PRUNED_MODELS_DIR,
    ONNX_THREADS,
    MAX_SEQUENCE_LENGTH,
)


def apply_magnitude_pruning(
    model: nn.Module,
    sparsity: float = 0.30
) -> Tuple[nn.Module, Dict[str, Any]]:
    """
    Applies genuine L1 unstructured magnitude-based weight pruning to all linear
    projection layers in the transformer backbone. Removes reparameterization
    to leave permanent zeroed weights.
    
    Args:
        model: PyTorch Sequence Classification model
        sparsity: Target fraction of weights to prune (0.0 to 0.9)
        
    Returns:
        (pruned_model, sparsity_metadata)
    """
    if not (0.0 < sparsity < 1.0):
        raise ValueError(f"Sparsity must be in range (0.0, 1.0), got {sparsity}")

    pruned_model = copy.deepcopy(model)
    pruned_model.eval()

    # Identify all candidate linear modules in transformer encoder
    linear_modules = []
    for name, module in pruned_model.named_modules():
        if isinstance(module, nn.Linear):
            # Target attention and intermediate feed-forward projections
            linear_modules.append((name, module))

    if not linear_modules:
        raise ValueError("No nn.Linear layers found to prune.")

    # Apply L1 unstructured magnitude pruning to each linear weight
    for name, module in linear_modules:
        prune.l1_unstructured(module, name="weight", amount=sparsity)
        # Remove pruning reparameterization so permanent zeros remain in weight tensor
        prune.remove(module, "weight")

    # Measure exact achieved sparsity
    total_params = 0
    total_zeros = 0
    layer_sparsity = {}

    for name, module in linear_modules:
        w = module.weight.data
        n_params = w.numel()
        n_zeros = (w == 0).sum().item()
        total_params += n_params
        total_zeros += n_zeros
        layer_sparsity[name] = {
            "params": n_params,
            "zeros": n_zeros,
            "sparsity_pct": round((n_zeros / n_params) * 100, 2)
        }

    overall_sparsity = total_zeros / total_params if total_params > 0 else 0.0

    metadata = {
        "target_sparsity": sparsity,
        "achieved_sparsity_pct": round(overall_sparsity * 100, 2),
        "pruned_linear_layers_count": len(linear_modules),
        "total_pruned_parameters": total_params,
        "zeroed_parameters": total_zeros,
        "reparameterization_removed": True,
        "layer_sparsity": layer_sparsity
    }

    return pruned_model, metadata


def export_pruned_model_to_onnx(
    pruned_model: nn.Module,
    output_dir: Optional[Path] = None,
    sparsity: float = 0.30
) -> Dict[str, Path]:
    """
    Exports a magnitude-pruned model to FP32 ONNX and dynamic INT8 ONNX formats.
    """
    if output_dir is None:
        output_dir = PRUNED_MODELS_DIR / f"sparsity_{int(sparsity * 100)}"
    output_dir.mkdir(parents=True, exist_ok=True)

    fp32_onnx_path = output_dir / "model_pruned_fp32.onnx"
    int8_onnx_path = output_dir / "model_pruned_int8.onnx"

    tokenizer = AutoTokenizer.from_pretrained(DEFAULT_SENTIMENT_MODEL)

    dummy_input = tokenizer(
        "Benchmark dummy text for graph export",
        return_tensors="pt",
        max_length=MAX_SEQUENCE_LENGTH,
        padding="max_length",
        truncation=True
    )
    dummy_input_ids = dummy_input["input_ids"]
    dummy_attention_mask = dummy_input["attention_mask"]

    pruned_model.eval()
    with torch.no_grad():
        torch.onnx.export(
            pruned_model,
            (dummy_input_ids, dummy_attention_mask),
            str(fp32_onnx_path),
            input_names=["input_ids", "attention_mask"],
            output_names=["logits"],
            dynamic_axes={
                "input_ids": {0: "batch_size", 1: "sequence_length"},
                "attention_mask": {0: "batch_size", 1: "sequence_length"},
                "logits": {0: "batch_size"},
            },
            opset_version=14,
            dynamo=False,
        )

    # Dynamic INT8 Quantization on Pruned Graph
    quantize_dynamic(
        model_input=str(fp32_onnx_path),
        model_output=str(int8_onnx_path),
        weight_type=QuantType.QInt8,
        per_channel=True,
        reduce_range=False,
    )

    return {
        "fp32_onnx": fp32_onnx_path,
        "int8_onnx": int8_onnx_path
    }


def get_compressed_size_mb(file_path: Path) -> float:
    """Computes gzipped file size in MB to demonstrate sparsity compressibility."""
    if not file_path.exists():
        return 0.0
    with open(file_path, "rb") as f_in:
        content = f_in.read()
    compressed = gzip.compress(content, compresslevel=6)
    return round(len(compressed) / (1024 * 1024), 2)


def run_pruning_pipeline(
    sparsity: float = 0.30,
    model_id: str = DEFAULT_SENTIMENT_MODEL
) -> Dict[str, Any]:
    """
    Executes complete magnitude pruning pipeline:
    1. Loads base fine-tuned model
    2. Applies L1 magnitude pruning & removes reparameterization
    3. Exports to ONNX FP32 and ONNX dynamic INT8
    4. Measures raw disk sizes and compressed (gzip) sizes
    5. Saves artifact metadata
    """
    print(f"Loading base model {model_id} for magnitude pruning...")
    base_model = AutoModelForSequenceClassification.from_pretrained(model_id)

    print(f"Applying L1 magnitude pruning at sparsity {sparsity:.2f}...")
    pruned_model, sparsity_meta = apply_magnitude_pruning(base_model, sparsity=sparsity)

    target_dir = PRUNED_MODELS_DIR / f"sparsity_{int(sparsity * 100)}"
    target_dir.mkdir(parents=True, exist_ok=True)

    print(f"Exporting pruned model to ONNX graphs at {target_dir}...")
    paths = export_pruned_model_to_onnx(pruned_model, output_dir=target_dir, sparsity=sparsity)

    fp32_raw_mb = round(paths["fp32_onnx"].stat().st_size / (1024 * 1024), 2)
    int8_raw_mb = round(paths["int8_onnx"].stat().st_size / (1024 * 1024), 2)

    fp32_gzip_mb = get_compressed_size_mb(paths["fp32_onnx"])
    int8_gzip_mb = get_compressed_size_mb(paths["int8_onnx"])

    result = {
        "model_id": model_id,
        "target_sparsity": sparsity,
        "achieved_sparsity_pct": sparsity_meta["achieved_sparsity_pct"],
        "total_pruned_parameters": sparsity_meta["total_pruned_parameters"],
        "zeroed_parameters": sparsity_meta["zeroed_parameters"],
        "artifacts": {
            "fp32_onnx": str(paths["fp32_onnx"]),
            "int8_onnx": str(paths["int8_onnx"]),
            "fp32_raw_size_mb": fp32_raw_mb,
            "int8_raw_size_mb": int8_raw_mb,
            "fp32_compressed_gzip_mb": fp32_gzip_mb,
            "int8_compressed_gzip_mb": int8_gzip_mb,
        },
        "sparsity_storage_finding": (
            "Dense ONNX matrix tensors store zero floats explicitly without dense file shrinkage, "
            f"but compressed archive size drops to {fp32_gzip_mb} MB (FP32 gzip) and {int8_gzip_mb} MB (INT8 gzip) "
            "due to repetitive zero-entropy runs."
        )
    }

    meta_file = target_dir / "pruning_metadata.json"
    with open(meta_file, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print(f"Pruning pipeline complete. Achieved sparsity: {sparsity_meta['achieved_sparsity_pct']}%")
    return result


if __name__ == "__main__":
    run_pruning_pipeline(sparsity=0.30)
