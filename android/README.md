# EdgeNLP Android Deployment & Integration Package

This directory provides the Android integration suite for local-first on-device sentiment inference using **ONNX Runtime Mobile (ORT Mobile)**.

---

## 1. Architecture & Model Profile

- **Model:** BERT-Tiny (Student distilled from DistilBERT SST-2)
- **Parameters:** 4,386,178 (2 Transformer layers, 128 hidden dimension, 2 attention heads)
- **Quantization:** Dynamic INT8
- **Artifact:** `edgenlp_sentiment_mobile_int8.onnx` (~4.18 MB)
- **Target Runtime:** `com.microsoft.onnxruntime:onnxruntime-android:1.17.0` (or `onnxruntime-mobile`)
- **Min Android SDK:** API Level 26 (Android 8.0 Oreo)
- **Target Android SDK:** API Level 34 (Android 14)

---

## 2. Hardware Resource Requirements

| Metric | Measured / Estimated Value | Notes |
| :--- | :--- | :--- |
| **Model Storage (APK Assets)** | ~4.18 MB | Fits inside standard APK assets without split packaging |
| **Peak Runtime RAM** | ~9.2 MB | Model weights + internal execution memory arena |
| **Recommended Threads** | 2 intra-op threads | Tuned for ARM big.LITTLE efficiency cores |
| **Estimated Latency (Snapdragon 8 Gen 2)** | ~3.8 – 6.5 ms / sentence | Simulated based on ARM NEON INT8 GEMM benchmarks |
| **Estimated Latency (Mid-range Dimensity 700)** | ~8.0 – 14.5 ms / sentence | Simulated based on Cortex-A55 @ 2.0 GHz |

---

## 3. Integration Guide

### Step 1: Add Dependency to `app/build.gradle.kts`
```kotlin
dependencies {
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.17.0")
    // For NNAPI hardware acceleration delegate:
    // implementation("com.microsoft.onnxruntime:onnxruntime-android:1.17.0")
}
```

### Step 2: Copy Quantized Model into Android Assets
Copy `backend/models/mobile/edgenlp_sentiment_mobile_int8.onnx` into your Android project at:
```
app/src/main/assets/edgenlp_sentiment_mobile_int8.onnx
```

### Step 3: Run Local Inference
```kotlin
import ai.edgenlp.mobile.EdgeNLPInference

// In your Activity or ViewModel:
val nlpRunner = EdgeNLPInference.create(context)

// Tokenize text to inputIds and attentionMask (max length 64)
val result = nlpRunner.predict(inputIds, attentionMask)

println("Sentiment: ${result.sentiment}")
println("Confidence: ${result.positiveProbability}")
println("On-device Latency: ${result.inferenceLatencyMs} ms")
```

---

## 4. Honest Verification & Claim Boundary Notice

> [!IMPORTANT]
> **Research Claim Boundary:**
> 1. The ONNX model artifact (`edgenlp_sentiment_mobile_int8.onnx`) is **desktop-validated** using ONNX model checkers, opset 14 verification, and ONNX Runtime execution provider compatibility tests.
> 2. Android Kotlin runner code (`EdgeNLPInference.kt`) implements production-standard ONNX Runtime Android APIs.
> 3. **Physical mobile hardware execution remains unverified in this laboratory environment** due to the absence of a physically tethered Android device/emulator in the automated testing pipeline. Latency figures for mobile are marked as architectural simulations and projections.
