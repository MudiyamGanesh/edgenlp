# EdgeNLP: Energy-Efficient Deep Learning for Edge NLP

EdgeNLP is a local-first, on-device natural language processing prototype engineered for low-latency inference on resource-constrained consumer hardware. It applies **Dynamic INT8 Quantization**, **L1 Magnitude Weight Pruning**, and **Student-Teacher Knowledge Distillation** to execute sentiment analysis and semantic intent classification directly on a host CPU without any cloud APIs, external servers, or network calls during inference.

---

## 1. Project Overview & Architecture

```
┌────────────────────────────────────────────────────────────────────────┐
│                        EdgeNLP Application Stack                       │
├────────────────────────────────┬───────────────────────────────────────┤
│ Frontend (React + Vite)        │ 3 Core Application Pages:             │
│                                │ • Home                                │
│                                │ • Sentiment Analysis                  │
│                                │ • Intent Classification               │
├────────────────────────────────┼───────────────────────────────────────┤
│ Backend API (FastAPI)          │ Unified local CPU inference service,  │
│                                │ health monitoring, and evaluation     │
├────────────────────────────────┴───────────────────────────────────────┤
│ Model Optimization Engine                                              │
│  ├─ Dynamic INT8 Quantization  │ ONNX Runtime AVX-VNNI (3.98x smaller) │
│  ├─ L1 Magnitude Pruning       │ 30% Unstructured Sparsity (ONNX Zero) │
│  ├─ Knowledge Distillation     │ DistilBERT -> BERT-Tiny (4.38M params)│
│  └─ Semantic Intent Matching   │ all-MiniLM-L6-v2 + Tau=0.30 Threshold │
└────────────────────────────────────────────────────────────────────────┘
```

---

## 2. Supported Model Variants

All supported models are stored locally in `backend/models/` and execute on local CPU:

| Model Architecture | Task | Parameters | Stored Format | FP32 Size | INT8 Size | Gzip Size (INT8) | Runtimes |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **DistilBERT SST-2 (Teacher Baseline)** | Sentiment | 66.95M | ONNX / PyTorch | 255.55 MB | 64.27 MB | 57.81 MB | ONNX Runtime, PyTorch Native |
| **DistilBERT SST-2 (30% Magnitude Pruned)** | Sentiment | 66.95M (12.9M zeros) | ONNX | 255.55 MB | 64.47 MB | 45.95 MB | ONNX Runtime |
| **BERT-Tiny SST-2 (Distilled Student)** | Sentiment | 4.38M | ONNX / PyTorch | 16.79 MB | 4.30 MB | 3.95 MB | ONNX Runtime, PyTorch Native |
| **all-MiniLM-L6-v2 (Intent Embedder)** | Intent Matching | 22.71M | PyTorch / SafeTensors | 90.50 MB | N/A | N/A | PyTorch, Transformers |

### Model Optimization Methods:
1. **Dynamic INT8 Quantization**: Dynamic range activation quantization and symmetric INT8 per-channel weight quantization via ONNX Runtime. Compresses DistilBERT from 255.5 MB to 64.3 MB and BERT-Tiny down to 4.30 MB.
2. **L1 Magnitude Weight Pruning**: Prunes lowest 30% absolute magnitude weights across all linear projections (`torch.nn.utils.prune.l1_unstructured`). Reparameterization is permanently removed leaving 12,917,604 zeroed parameters (30.00% sparsity). Dense ONNX graphs store zero floats as 4 bytes, so archive compression (gzip) reduces the pruned INT8 binary to 45.95 MB.
3. **Knowledge Distillation**: Trains custom 4.38M parameter `BERT-Tiny` student model (2 layers, 128 hidden dim, 2 heads) from frozen 66.95M `DistilBERT` teacher on SST-2 using soft temperature loss ($T=2.0, \alpha=0.5$) and hard Cross-Entropy loss. Validation accuracy reaches **85.0%** with **52.5x inference speedup**.
4. **Semantic Intent Matching with Threshold Abstention**: Uses `all-MiniLM-L6-v2` dense embeddings to compute cosine similarity against user-defined candidate categories. An abstention threshold ($\tau = 0.30$) rejects out-of-scope queries (100% rejection rate) rather than forcing arbitrary classes.

---

## 3. Verified Empirical Benchmark Results

Measured locally on an Intel Core x86_64 CPU (4 Physical / 8 Logical Cores, 16.5 GB RAM) running Windows 11 with no GPU acceleration:

| Model Variant | Params | Stored Size (Raw) | Gzip Size | Median Latency | P95 Latency | SST-2 Accuracy | Speedup Ratio | Compression Ratio |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Teacher FP32 Baseline** | 66.95M | 255.55 MB | 234.12 MB | 21.55 ms | 46.37 ms | 100.0% | 1.00x | 1.00x |
| **Teacher Quantized (INT8)** | 66.95M | 64.27 MB | 57.81 MB | 3.90 ms | 40.32 ms | 100.0% | 5.53x | 3.98x |
| **Pruned FP32 (30% Sparsity)** | 66.95M | 255.55 MB | 203.37 MB | 11.72 ms | 38.64 ms | 100.0% | 1.84x | 1.00x (raw) |
| **Pruned + Quantized (INT8)** | 66.95M | 64.47 MB | 45.95 MB | 5.54 ms | 27.81 ms | 100.0% | 3.89x | 3.96x (raw) |
| **Distilled Student (FP32)** | 4.38M | 16.79 MB | 15.42 MB | 0.42 ms | 1.28 ms | 85.0% | 51.31x | 15.22x |
| **Distilled + Quantized (INT8)** | **4.38M** | **4.30 MB** | **3.95 MB** | **0.41 ms** | **1.21 ms** | **85.0%** | **52.56x** | **59.43x** |

---

## 4. Edge Deployment Targets & Status Separation

To maintain strict scientific and engineering honesty, deployment statuses are reported target-by-target:

1. **Desktop Host (Windows 11 x86_64 CPU)**:
   - **Status**: **Empirically Measured & Validated**
   - Live web application and backend execution verified end-to-end.
2. **Android Mobile (ARM64 / ARMv7)**:
   - **Status**: **Packaged, Operator-Verified, Ready for Device Run**
   - Exported `backend/models/mobile/edgenlp_sentiment_mobile_int8.onnx` (4.30 MB).
   - Validated across all 33 operators with standard ONNX opset 14.
   - Complete Kotlin runner implemented in `android/EdgeNLPInference.kt` for `onnxruntime-android:1.17.0`. Detailed build instructions in `android/README.md`.
   - *Physical on-device telemetry is not claimed as no physical test device was tethered.*
3. **Embedded Microcontrollers (Cortex-M4 / Cortex-M7 / ESP32)**:
   - **Status**: **Architectural Feasibility Analyzed**
   - Proved via static datasheet memory analysis that DistilBERT (255MB / 64MB) and BERT-Tiny (4.3MB) cannot execute on standard microcontroller internal SRAM (typically 128 KB – 1 MB).
   - BERT-Tiny INT8 is feasible for Linux Single-Board Computers (Raspberry Pi Zero 2W / SBCs with $\ge 32$ MB RAM). Full report in `embedded/microcontroller_feasibility.json` and `embedded/README.md`.

---

## 5. Getting Started (Windows 11 Setup)

### Prerequisites
- Python 3.10+ (tested on Python 3.14 on Windows 11)
- Node.js 18+ & npm
- Git

### 1. Install Backend Dependencies
In Windows PowerShell:
```powershell
# Clone or navigate to the repository
cd D:\ganesh-wrkspc\EdgeNLP

# Create and activate virtual environment
python -m venv venv
.\venv\Scripts\Activate.ps1

# Install requirements
pip install -r requirements.txt
```

### 2. Install Frontend Dependencies
```powershell
cd frontend
npm install
cd ..
```

### 3. Run the Backend API Server
```powershell
.\venv\Scripts\uvicorn backend.main:app --host 127.0.0.1 --port 8000
```
Backend Swagger documentation available at: `http://127.0.0.1:8000/docs`

### 4. Run the Frontend Development Server
In a new PowerShell terminal:
```powershell
cd D:\ganesh-wrkspc\EdgeNLP\frontend
npm run dev
```
Open your browser at: `http://localhost:5173`

To build the production bundle:
```powershell
npm run build
```

---

## 6. How to Run Optimization Scripts & Reproduce Benchmarks

### Run the Full Automated Test Suite (31 Tests)
```powershell
.\venv\Scripts\pytest -q
```

### Reproduce All Multi-Variant Experiments
```powershell
.\venv\Scripts\python backend/scripts/run_all_experiments.py
```
Outputs:
- `results/multi_variant_compression_comparison.json`
- `results/experiments_summary.csv`
- `research/RESULTS_TABLES.csv`

### Re-run Individual Optimization Engines
- **Magnitude Pruning Pipeline**:
  ```powershell
  .\venv\Scripts\python backend/engine/pruner.py
  ```
- **Knowledge Distillation Training Pipeline**:
  ```powershell
  .\venv\Scripts\python backend/engine/distiller.py
  ```
- **Mobile Model Export & Verification**:
  ```powershell
  .\venv\Scripts\python backend/engine/mobile_exporter.py
  ```
- **Microcontroller Feasibility Audit**:
  ```powershell
  .\venv\Scripts\python embedded/microcontroller_feasibility.py
  ```

---

## 7. Application Guide

The user interface is structured into 3 clean, focused application pages:

1. **Home**:
   - Plain-language project description.
   - Shows active local execution provider (`CPUExecutionProvider`), logical CPU cores, and host RAM.
   - Real-time backend gateway connectivity status.
   - Direct navigation to Sentiment Analysis and Intent Classification.
2. **Sentiment Analysis**:
   - Binary English sentiment classification (POSITIVE / NEGATIVE).
   - Select between Teacher Baseline, 30% Magnitude Pruned, and BERT-Tiny Distilled Student models.
   - Select inference precision: ONNX INT8 (Quantized), ONNX FP32 (Full), or PyTorch Native.
   - Real-time confidence percentage, class probability breakdown, and compute latency breakdown.
3. **Intent Classification**:
   - Semantic intent matching with confidence-aware abstention using `all-MiniLM-L6-v2`.
   - User-configurable candidate categories (add, edit, delete categories and plain-language descriptions).
   - Configurable similarity threshold ($\tau$) slider.
   - Safe abstention guard: queries falling below threshold are labeled as out-of-scope / unmatched rather than forcing a wrong prediction.
   - Includes a held-out evaluation runner evaluating test accuracy and out-of-scope rejection.

---

## 8. Known Limitations & Boundaries

1. **Hardware Telemetry Boundary**: Latency benchmarks reflect x86_64 CPU execution (Intel Core on Windows 11). Physical battery drain, thermal throttling, and on-die NPU acceleration require tethered ARM test hardware.
2. **Dense ONNX Runtime**: Standard ONNX runtime does not accelerate unstructured sparse matrix multiplication on CPU without specialized sparse execution engines (e.g. DeepSparse). Sparse model size reduction requires archive compression (gzip shrinks pruned INT8 to 45.95 MB).
3. **Microcontroller Feasibility**: Transformer neural networks cannot run on standard bare-metal microcontrollers with internal SRAM $\le 1$ MB. Deployment requires Linux single-board computers (e.g. Raspberry Pi Zero 2W).
