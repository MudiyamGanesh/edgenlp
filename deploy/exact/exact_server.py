import os
import time
from pathlib import Path
from typing import Dict, Any

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from tokenizers import Tokenizer

MODEL_DIR = Path(os.getenv("EXACT_MODEL_DIR", "/app/model"))
ONNX_PATH = MODEL_DIR / "model_fp32.onnx"
TOKENIZER_PATH = MODEL_DIR / "tokenizer" / "tokenizer.json"
MAX_SEQUENCE_LENGTH = 128
LABELS = ["NEGATIVE", "POSITIVE"]

app = FastAPI(title="EdgeNLP Exact FP32 Service", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_tokenizer: Tokenizer | None = None
_session: ort.InferenceSession | None = None


def _get_runtime():
    global _tokenizer, _session
    if _tokenizer is None:
        tok = Tokenizer.from_file(str(TOKENIZER_PATH))
        tok.enable_truncation(max_length=MAX_SEQUENCE_LENGTH)
        _tokenizer = tok
    if _session is None:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        opts.enable_cpu_mem_arena = False
        opts.enable_mem_pattern = False
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        _session = ort.InferenceSession(str(ONNX_PATH), opts, providers=["CPUExecutionProvider"])
    return _tokenizer, _session


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1)
    model_id: str = Field(default="distilbert/distilbert-base-uncased-finetuned-sst-2-english")
    precision: str = Field(default="fp32")


@app.get("/api/health")
def health() -> Dict[str, Any]:
    return {"status": "healthy", "service": "edgenlp-sentiment-exact"}


@app.post("/api/predict")
def predict_exact(req: PredictRequest) -> Dict[str, Any]:
    text = req.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Input text cannot be empty.")

    tok, sess = _get_runtime()

    t0 = time.perf_counter()
    enc = tok.encode(text)
    input_ids = np.array([enc.ids], dtype=np.int64)
    attention_mask = np.array([enc.attention_mask], dtype=np.int64)
    tokenization_ms = round((time.perf_counter() - t0) * 1000, 3)

    t1 = time.perf_counter()
    raw_logits = sess.run(["logits"], {"input_ids": input_ids, "attention_mask": attention_mask})[0][0]
    inference_ms = round((time.perf_counter() - t1) * 1000, 3)

    exp = np.exp(raw_logits - np.max(raw_logits))
    probs = exp / np.sum(exp)
    idx = int(np.argmax(probs))

    return {
        "text": req.text,
        "model_id": req.model_id,
        "precision": "fp32",
        "predicted_label": LABELS[idx],
        "confidence": round(float(probs[idx]), 4),
        "predicted_class_index": idx,
        "class_scores": {LABELS[i]: round(float(probs[i]), 4) for i in range(len(LABELS))},
        "token_count": int(input_ids.shape[1]),
        "tokenization_time_ms": tokenization_ms,
        "inference_time_ms": inference_ms,
        "total_latency_ms": round(tokenization_ms + inference_ms, 3),
    }
