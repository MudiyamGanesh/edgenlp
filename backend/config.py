import os
from pathlib import Path

# Paths
BACKEND_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BACKEND_DIR.parent
BASE_DIR = PROJECT_ROOT
MODELS_CACHE_DIR = BACKEND_DIR / "models"
MODELS_DIR = MODELS_CACHE_DIR
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"

# Ensure directories exist
MODELS_CACHE_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Hardware & Execution Environment
ONNX_THREADS = max(1, os.cpu_count() or 4)

# Model Registry Configuration
DEFAULT_SENTIMENT_MODEL = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"
DISTILBERT_MODEL_ID = DEFAULT_SENTIMENT_MODEL
DEFAULT_INTENT_MODEL = "transformersbook/distilbert-base-uncased-distilled-clinc"
FALLBACK_INTENT_MODEL = "lxyuan/banking-intent-distilbert-classifier"
SEMANTIC_INTENT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Optimization Artifact Directories
PRUNED_MODELS_DIR = BACKEND_DIR / "models" / "pruned"
DISTILLED_MODELS_DIR = BACKEND_DIR / "models" / "distilled"
MOBILE_MODELS_DIR = BACKEND_DIR / "models" / "mobile"
PRUNED_MODELS_DIR.mkdir(parents=True, exist_ok=True)
DISTILLED_MODELS_DIR.mkdir(parents=True, exist_ok=True)
MOBILE_MODELS_DIR.mkdir(parents=True, exist_ok=True)

# Benchmarking Parameters
DEFAULT_WARMUP_RUNS = 5
DEFAULT_BENCHMARK_RUNS = 30
MAX_SEQUENCE_LENGTH = 128
