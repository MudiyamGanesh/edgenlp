# EdgeNLP Microcontroller & Ultra-Constrained Edge Feasibility Package

This directory provides the architectural constraint analysis, memory profiling, and C header definitions for deploying Edge NLP models onto microcontroller-class systems (e.g. ARM Cortex-M4/M7, Espressif ESP32, Raspberry Pi RP2040).

---

## 1. Executive Feasibility Summary

| Model Variant | Flash ROM Required | Activation SRAM Arena | STM32F4 (512K/96K) | STM32H7 (2M/1M) | ESP32 (4M/320K) | RPi Zero 2W (16GB/512MB) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **DistilBERT FP32** (66.9M params) | 255.55 MB | ~32 MB | ❌ Infeasible | ❌ Infeasible | ❌ Infeasible | ⚠️ Constrained |
| **DistilBERT INT8** (66.9M params) | 64.27 MB | ~16 MB | ❌ Infeasible | ❌ Infeasible | ❌ Infeasible | ✅ Feasible |
| **BERT-Tiny FP32** (4.38M params) | 16.73 MB | ~2.0 MB | ❌ Infeasible | ❌ Infeasible | ❌ Infeasible | ✅ Feasible |
| **BERT-Tiny INT8** (4.38M params) | 4.18 MB | ~1.0 MB | ❌ Infeasible | ❌ Infeasible | ⚠️ Exceeds SRAM | ✅ Feasible |
| **Micro Linear Head** (130 params) | 0.13 KB | 4.0 KB | ✅ Feasible | ✅ Feasible | ✅ Feasible | ✅ Feasible |

---

## 2. Key Microcontroller Architectural Bottlenecks

### A. Internal SRAM Memory Barrier
Standard Cortex-M microcontrollers have between 64 KB and 1024 KB of internal SRAM.
Even the distilled **BERT-Tiny** student model requires:
- 4.18 MB to store INT8 weights (fits in external SPI/QSPI Flash on ESP32 or large flash boards).
- ~1.0 MB of scratchpad SRAM for intermediate activation tensors (LayerNorm, QKV dot products, feed-forward projections).
Internal SRAM on STM32F4 (96 KB) or ESP32 internal SRAM (~320 KB usable) is **insufficient** for full Transformer multi-head attention without external PSRAM chips.

### B. Runtime Kernel & Operator Support
- **TensorFlow Lite for Microcontrollers (TFLite Micro)** supports standard CNN, RNN, and FC operators (Conv2D, DepthwiseConv2D, FullyConnected, Softmax, Add, Reshape).
- Native Transformer Multi-Head Self-Attention is **not included** in standard upstream TFLite Micro kernels. Deploying a Transformer requires either custom fused attention C++ kernels with CMSIS-NN SIMD or hybrid offloading.

---

## 3. Included Artifacts

1. `microcontroller_feasibility.py`: Automated memory boundary calculator evaluating exact model bytes against MCU datasheets. Outputs `microcontroller_feasibility.json`.
2. `student_mcu_model.h`: C/C++ header defining memory arena constraints, model constants, and a 4KB tensor arena simulation for micro-classifiers.

---

## 4. Honest Verification & Claim Boundary Notice

> [!CAUTION]
> **No Claim of Physical Microcontroller Execution:**
> 1. All results reported in this section represent **static memory analysis and architectural feasibility calculations**, derived directly from MCU datasheet memory limits and compiled weight tensors.
> 2. **EdgeNLP does not claim that the full DistilBERT or BERT-Tiny model has been executed on physical microcontroller hardware.**
> 3. Microcontroller deployment for Transformer architectures is documented as **architecturally constrained on internal SRAM**, and physical execution is declared **UNVERIFIED**.
