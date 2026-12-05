"""Microcontroller and Ultra-Constrained Edge Feasibility Analyzer for EdgeNLP.

Analyzes architectural constraints, Flash, SRAM, Tensor Arena, and operator
feasibility for deploying NLP models onto microcontroller-class hardware
(e.g., ARM Cortex-M4/M7, ESP32, and Raspberry Pi RP2040).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict

logger = logging.getLogger("edgenlp.embedded")
if not logger.handlers:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

EMBEDDED_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EMBEDDED_DIR.parent


# Realistic representative microcontroller specifications
MCU_HARDWARE_TARGETS = {
    "STM32F401RE_CortexM4": {
        "name": "STM32F401RE (ARM Cortex-M4 @ 84MHz)",
        "flash_kb": 512,
        "sram_kb": 96,
        "fpu": "Single-precision hardware FPU",
        "tflite_micro_supported": True,
    },
    "STM32H743ZI_CortexM7": {
        "name": "STM32H743ZI (ARM Cortex-M7 @ 480MHz)",
        "flash_kb": 2048,
        "sram_kb": 1024,
        "fpu": "Double-precision hardware FPU",
        "tflite_micro_supported": True,
    },
    "ESP32_Xtensa": {
        "name": "ESP32-WROOM-32 (Xtensa Dual-Core @ 240MHz)",
        "flash_kb": 4096,  # External SPI Flash
        "sram_kb": 520,   # ~320KB usable SRAM
        "fpu": "Single-precision hardware FPU",
        "tflite_micro_supported": True,
    },
    "RaspberryPi_RP2040": {
        "name": "Raspberry Pi RP2040 (Dual Cortex-M0+ @ 133MHz)",
        "flash_kb": 2048,  # External QSPI Flash
        "sram_kb": 264,
        "fpu": "No hardware FPU (Software emulation)",
        "tflite_micro_supported": True,
    },
    "CortexA_SBC_Baseline": {
        "name": "Raspberry Pi Zero 2 W (Quad Cortex-A53 @ 1GHz)",
        "flash_kb": 16 * 1024 * 1024,  # 16 GB MicroSD
        "sram_kb": 512 * 1024,         # 512 MB LPDDR2
        "fpu": "ARM NEON SIMD + VFPv4",
        "tflite_micro_supported": True,
    },
}

MODEL_ARCHITECTURES = {
    "DistilBERT_FP32": {
        "name": "DistilBERT-base-uncased (Reference Teacher)",
        "parameters": 66_955_010,
        "bytes_per_param": 4,
        "weights_flash_kb": 66_955_010 * 4 / 1024,
        "weights_flash_mb": 255.55,
        "activation_ram_kb": 32_000,  # ~32 MB peak activation working buffer
    },
    "DistilBERT_INT8": {
        "name": "DistilBERT Dynamic INT8 Quantized",
        "parameters": 66_955_010,
        "bytes_per_param": 1,
        "weights_flash_kb": 66_955_010 * 1 / 1024,
        "weights_flash_mb": 64.27,
        "activation_ram_kb": 16_000,
    },
    "BERT_Tiny_FP32": {
        "name": "BERT-Tiny Student FP32 (2L-128H)",
        "parameters": 4_386_178,
        "bytes_per_param": 4,
        "weights_flash_kb": 4_386_178 * 4 / 1024,
        "weights_flash_mb": 16.73,
        "activation_ram_kb": 2_048,   # ~2 MB activation arena
    },
    "BERT_Tiny_INT8": {
        "name": "BERT-Tiny Student INT8 (2L-128H)",
        "parameters": 4_386_178,
        "bytes_per_param": 1,
        "weights_flash_kb": 4_386_178 * 1 / 1024,
        "weights_flash_mb": 4.18,
        "activation_ram_kb": 1_024,   # ~1 MB activation arena
    },
    "Micro_Linear_Classifier_INT8": {
        "name": "Micro Embedding Classifier Head (64-dim, 2-class INT8)",
        "parameters": 130,            # 64*2 weights + 2 biases
        "bytes_per_param": 1,
        "weights_flash_kb": 0.13,
        "weights_flash_mb": 0.0001,
        "activation_ram_kb": 4.0,     # 4 KB Tensor Arena
    },
}


def analyze_mcu_feasibility() -> Dict[str, Any]:
    """Evaluates feasibility matrices across hardware targets and model architectures."""
    matrix = {}

    for model_key, model_info in MODEL_ARCHITECTURES.items():
        matrix[model_key] = {
            "model_name": model_info["name"],
            "parameters": model_info["parameters"],
            "flash_required_kb": round(model_info["weights_flash_kb"], 1),
            "ram_required_kb": round(model_info["activation_ram_kb"], 1),
            "compatibility": {},
        }

        for target_key, target in MCU_HARDWARE_TARGETS.items():
            flash_ok = model_info["weights_flash_kb"] <= target["flash_kb"]
            ram_ok = model_info["activation_ram_kb"] <= target["sram_kb"]

            if flash_ok and ram_ok:
                verdict = "FEASIBLE"
                reason = "Both model weight Flash and runtime SRAM arena fit within target hardware limits."
            elif not flash_ok and not ram_ok:
                verdict = "INFEASIBLE_FLASH_AND_RAM"
                reason = (
                    f"Exceeds Flash by {model_info['weights_flash_kb'] - target['flash_kb']:.1f} KB and "
                    f"RAM by {model_info['activation_ram_kb'] - target['sram_kb']:.1f} KB."
                )
            elif not flash_ok:
                verdict = "INFEASIBLE_FLASH"
                reason = f"Flash capacity exceeded by {model_info['weights_flash_kb'] - target['flash_kb']:.1f} KB."
            else:
                verdict = "INFEASIBLE_RAM"
                reason = f"Runtime SRAM activation arena exceeded by {model_info['activation_ram_kb'] - target['sram_kb']:.1f} KB."

            matrix[model_key]["compatibility"][target_key] = {
                "verdict": verdict,
                "detail": reason,
            }

    report = {
        "title": "EdgeNLP Microcontroller & Edge Hardware Feasibility Report",
        "methodology": "Rigorous hardware constraint static profiling against official datasheet memory layouts.",
        "findings_summary": (
            "1. Full DistilBERT (FP32 & INT8) is strictly infeasible on all Cortex-M and ESP32 class microcontrollers due to requiring 64MB–255MB Flash and 16MB–32MB RAM.\n"
            "2. Distilled BERT-Tiny INT8 (4.18 MB Flash, ~1 MB RAM) is feasible on edge Single-Board Computers (Raspberry Pi Zero 2W / Cortex-A53), but still exceeds standard microcontroller internal SRAM (e.g., STM32F4 96KB, ESP32 320KB).\n"
            "3. Microcontroller NLP requires either external PSRAM/QSPI Flash architectures or specialized micro-heads (e.g. 64-dim linear projection, 4KB arena).\n"
            "4. Operator constraint: TFLite Micro standard kernels lack native Multi-Head Self-Attention layers without proprietary CMSIS-NN extensions or custom operator bindings."
        ),
        "hardware_targets": MCU_HARDWARE_TARGETS,
        "model_matrix": matrix,
        "verification_status": "Theoretical memory boundary calculation complete. Physical MCU execution unverified due to lack of connected physical hardware board."
    }

    report_path = EMBEDDED_DIR / "microcontroller_feasibility.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    logger.info(f"Generated microcontroller feasibility report at {report_path}")
    return report


def generate_c_header() -> Path:
    """Generates a C header file (student_mcu_model.h) with memory footprint constants and micro-arena definition."""
    header_path = EMBEDDED_DIR / "student_mcu_model.h"
    content = """/**
 * EdgeNLP Microcontroller Model Header
 *
 * Provides static memory arena definitions, model architecture metadata,
 * and deployment constraints for ultra-constrained edge devices.
 * Generated by EdgeNLP Research Suite.
 */

#ifndef EDGENLP_STUDENT_MCU_MODEL_H
#define EDGENLP_STUDENT_MCU_MODEL_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

// Architecture Constants
#define EDGENLP_STUDENT_MODEL_NAME          "BERT-Tiny-2L-128H"
#define EDGENLP_STUDENT_PARAM_COUNT         4386178UL
#define EDGENLP_STUDENT_FP32_BYTES          17544712UL
#define EDGENLP_STUDENT_INT8_BYTES          4386178UL

// Microcontroller Deployment Constraints
#define EDGENLP_MIN_SRAM_ARENA_BYTES        (1024UL * 1024UL)      // 1 MB SRAM required for transformer activation buffers
#define EDGENLP_MIN_FLASH_ROM_BYTES         (4UL * 1024UL * 1024UL) // 4.18 MB Flash required for INT8 weights

// Micro-Head (Linear Classifier on Pre-extracted 64-dim Embeddings)
#define EDGENLP_MICRO_HEAD_INPUT_DIM        64
#define EDGENLP_MICRO_HEAD_NUM_CLASSES      2
#define EDGENLP_MICRO_HEAD_ARENA_SIZE_BYTES 4096

typedef struct {
    int8_t weights[EDGENLP_MICRO_HEAD_NUM_CLASSES][EDGENLP_MICRO_HEAD_INPUT_DIM];
    int32_t bias[EDGENLP_MICRO_HEAD_NUM_CLASSES];
    float input_scale;
    int32_t input_zero_point;
    float output_scale;
    int32_t output_zero_point;
} edgenlp_micro_classifier_t;

// Example simulated 4KB Tensor Arena buffer for MCU runtime testing
static uint8_t tensor_arena[EDGENLP_MICRO_HEAD_ARENA_SIZE_BYTES] __attribute__((aligned(16)));

/**
 * @brief Evaluates whether a target board satisfies EdgeNLP RAM and Flash requirements.
 * @param available_flash_kb Flash memory in kilobytes
 * @param available_sram_kb SRAM memory in kilobytes
 * @return 1 if feasible, 0 if memory constraints are violated.
 */
static inline int edgenlp_check_mcu_feasibility(uint32_t available_flash_kb, uint32_t available_sram_kb) {
    if (available_flash_kb < (EDGENLP_STUDENT_INT8_BYTES / 1024)) return 0;
    if (available_sram_kb < (EDGENLP_MIN_SRAM_ARENA_BYTES / 1024)) return 0;
    return 1;
}

#ifdef __cplusplus
}
#endif

#endif // EDGENLP_STUDENT_MCU_MODEL_H
"""
    with open(header_path, "w", encoding="utf-8") as f:
        f.write(content)
    logger.info(f"Generated C header at {header_path}")
    return header_path


if __name__ == "__main__":
    analyze_mcu_feasibility()
    generate_c_header()
