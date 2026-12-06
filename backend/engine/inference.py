import gc
import os
import time
from typing import Dict, Any, Optional, Tuple, List
import numpy as np
import onnxruntime as ort
from transformers import AutoTokenizer

from backend.config import MAX_SEQUENCE_LENGTH, ONNX_THREADS
from backend.engine.model_registry import get_model_metadata, SUPPORTED_MODELS
from backend.engine.quantizer import get_model_paths, quantize_to_int8, export_to_onnx


class InferenceSessionManager:
    """
    Manages cached PyTorch models, tokenizers, and ONNX Runtime inference sessions
    to prevent repeated disk loads and measure actual execution times cleanly.
    """
    def __init__(self):
        self._tokenizers: Dict[str, Any] = {}
        self._pytorch_models: Dict[str, Any] = {}
        self._ort_sessions: Dict[str, ort.InferenceSession] = {}
        self._ort_mtimes: Dict[str, float] = {}
        self._pytorch_models: Dict[str, Any] = {}
        self._pt_mtimes: Dict[str, float] = {}
        self._configs: Dict[str, Any] = {}

    def invalidate_cache(self, model_id: Optional[str] = None):
        """Invalidate in-memory cached sessions and models."""
        if model_id:
            keys_to_del = [k for k in self._ort_sessions if k.startswith(f"{model_id}:")]
            for k in keys_to_del:
                self._ort_sessions.pop(k, None)
                self._ort_mtimes.pop(k, None)
            self._pytorch_models.pop(model_id, None)
            self._pt_mtimes.pop(model_id, None)
            self._configs.pop(model_id, None)
            self._tokenizers.pop(model_id, None)
        else:
            self._ort_sessions.clear()
            self._ort_mtimes.clear()
            self._pytorch_models.clear()
            self._pt_mtimes.clear()
            self._configs.clear()
            self._tokenizers.clear()

    def get_config(self, model_id: str):
        if model_id not in self._configs:
            lookup_id = model_id
            if model_id in ["distilbert-sst2-pruned", "bert-tiny-sst2-distilled"]:
                lookup_id = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"
            from transformers import AutoConfig
            try:
                self._configs[model_id] = AutoConfig.from_pretrained(lookup_id)
            except Exception:
                self._configs[model_id] = None
        return self._configs[model_id]

    def get_tokenizer(self, model_id: str):
        lookup_id = model_id
        if model_id in ["distilbert-sst2-pruned", "bert-tiny-sst2-distilled"]:
            lookup_id = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"

        if lookup_id not in self._tokenizers:
            self._tokenizers[lookup_id] = AutoTokenizer.from_pretrained(lookup_id)
        return self._tokenizers[lookup_id]

    def get_pytorch_model(self, model_id: str):
        import torch
        from transformers import AutoModelForSequenceClassification

        if model_id == "bert-tiny-sst2-distilled":
            from backend.engine.distiller import KnowledgeDistiller
            distiller = KnowledgeDistiller()
            weights_path = distiller.output_dir / "student_model.pt"
            current_mtime = weights_path.stat().st_mtime if weights_path.exists() else 0.0

            if model_id in self._pytorch_models and self._pt_mtimes.get(model_id) == current_mtime:
                return self._pytorch_models[model_id]

            model = distiller.build_student_model(pretrained=True)
            if weights_path.exists():
                model.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
            model.eval()
            self._pytorch_models[model_id] = model
            self._pt_mtimes[model_id] = current_mtime
            return model

        if model_id not in self._pytorch_models:
            if model_id == "distilbert-sst2-pruned":
                model = AutoModelForSequenceClassification.from_pretrained("distilbert/distilbert-base-uncased-finetuned-sst-2-english")
            else:
                model = AutoModelForSequenceClassification.from_pretrained(model_id)
            model.eval()
            self._pytorch_models[model_id] = model
        return self._pytorch_models[model_id]

    def _create_ort_session(self, onnx_path: str) -> ort.InferenceSession:
        low_mem = os.getenv("LOW_MEMORY_MODE", "").lower() in ("1", "true", "yes")
        sess_options = ort.SessionOptions()
        sess_options.intra_op_num_threads = 2 if low_mem else ONNX_THREADS
        sess_options.inter_op_num_threads = 1
        if low_mem:
            sess_options.enable_cpu_mem_arena = False
            sess_options.enable_mem_pattern = False
            sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        else:
            sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        return ort.InferenceSession(onnx_path, sess_options, providers=["CPUExecutionProvider"])

    def get_ort_session(self, model_id: str, precision: str) -> ort.InferenceSession:
        key = f"{model_id}:{precision}"
        paths = get_model_paths(model_id)
        if precision.lower() == "int8":
            if not paths["int8_onnx"].exists():
                quantize_to_int8(model_id)
            target_path = paths["int8_onnx"]
        else:  # fp32
            if not paths["fp32_onnx"].exists():
                export_to_onnx(model_id)
            target_path = paths["fp32_onnx"]

        current_mtime = target_path.stat().st_mtime if target_path.exists() else 0.0
        if key in self._ort_sessions and self._ort_mtimes.get(key) == current_mtime:
            return self._ort_sessions[key]

        # Keep at most one ORT session in memory on constrained environments (e.g. 512MB RAM)
        if self._ort_sessions:
            self._ort_sessions.clear()
            self._ort_mtimes.clear()
            gc.collect()

        if os.getenv("LOW_MEMORY_MODE", "").lower() in ("1", "true", "yes"):
            from backend.engine.intent_matcher import intent_matcher
            intent_matcher.unload()

        session = self._create_ort_session(str(target_path))
        self._ort_sessions[key] = session
        self._ort_mtimes[key] = current_mtime
        return session


# Global session manager instance
session_manager = InferenceSessionManager()


def softmax(logits: np.ndarray) -> np.ndarray:
    exp = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
    return exp / np.sum(exp, axis=-1, keepdims=True)


def predict(
    text: str,
    model_id: str,
    precision: str = "fp32"
) -> Dict[str, Any]:
    """
    Perform local text classification using PyTorch, ONNX FP32, or ONNX INT8.
    Accurately isolates tokenization time, raw inference time, and total latency.
    """
    if not text or not text.strip():
        raise ValueError("Input text cannot be empty.")

    meta = get_model_metadata(model_id)
    tokenizer = session_manager.get_tokenizer(model_id)

    # 1. Tokenization timing
    t0 = time.perf_counter()
    inputs = tokenizer(
        text,
        max_length=MAX_SEQUENCE_LENGTH,
        padding=True,
        truncation=True,
        return_tensors="np"
    )
    tokenization_time_ms = round((time.perf_counter() - t0) * 1000, 3)

    # 2. Inference execution timing
    precision_clean = precision.lower().strip()
    if precision_clean == "pytorch":
        import torch
        pt_model = session_manager.get_pytorch_model(model_id)
        pt_inputs = {
            "input_ids": torch.tensor(inputs["input_ids"], dtype=torch.long),
            "attention_mask": torch.tensor(inputs["attention_mask"], dtype=torch.long)
        }
        t1 = time.perf_counter()
        with torch.no_grad():
            outputs = pt_model(**pt_inputs)
            raw_logits = outputs.logits.detach().cpu().numpy()[0]
        inference_time_ms = round((time.perf_counter() - t1) * 1000, 3)
    else:
        # ONNX FP32 or ONNX INT8
        session = session_manager.get_ort_session(model_id, precision_clean)
        ort_inputs = {
            "input_ids": inputs["input_ids"].astype(np.int64),
            "attention_mask": inputs["attention_mask"].astype(np.int64)
        }
        t1 = time.perf_counter()
        ort_outputs = session.run(["logits"], ort_inputs)
        raw_logits = ort_outputs[0][0]
        inference_time_ms = round((time.perf_counter() - t1) * 1000, 3)

    total_time_ms = round(tokenization_time_ms + inference_time_ms, 3)

    # 3. Probabilities and labels
    probs = softmax(raw_logits)
    predicted_idx = int(np.argmax(probs))
    confidence = float(probs[predicted_idx])

    # Resolve label names
    id2label = getattr(tokenizer, "id2label", None)
    if not id2label:
        config = session_manager.get_config(model_id)
        if config and hasattr(config, "id2label") and config.id2label:
            id2label = {int(k): v for k, v in config.id2label.items()}
    if not id2label and meta and meta.classes:
        id2label = {i: c for i, c in enumerate(meta.classes)}
    elif not id2label and precision_clean == "pytorch":
        pt_model = session_manager.get_pytorch_model(model_id)
        id2label = getattr(pt_model.config, "id2label", None)

    if id2label and predicted_idx in id2label:
        predicted_label = id2label[predicted_idx]
        class_scores = {id2label[i]: float(probs[i]) for i in range(len(probs))}
    elif meta and meta.classes and predicted_idx < len(meta.classes):
        predicted_label = meta.classes[predicted_idx]
        class_scores = {meta.classes[i]: float(probs[i]) for i in range(len(meta.classes))}
    else:
        predicted_label = f"CLASS_{predicted_idx}"
        class_scores = {f"CLASS_{i}": float(probs[i]) for i in range(len(probs))}

    return {
        "text": text,
        "model_id": model_id,
        "precision": precision_clean,
        "predicted_label": predicted_label,
        "confidence": round(confidence, 4),
        "predicted_class_index": predicted_idx,
        "class_scores": {k: round(v, 4) for k, v in class_scores.items()},
        "token_count": int(np.sum(inputs["attention_mask"])),
        "tokenization_time_ms": tokenization_time_ms,
        "inference_time_ms": inference_time_ms,
        "total_latency_ms": total_time_ms
    }
