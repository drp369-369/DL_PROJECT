# EcoLens AI — Experiment Tracking Register

**Course:** CS3202 Deep Learning, Semester V  
**Project:** EcoLens AI

This document serves as the canonical register for all model training and evaluation experiments across team members. Every official run must be recorded here to ensure full reproducibility.

---

## Experiment Register

| Exp ID | Date | Contributor | Model Architecture | Split Seed | Epochs | Batch Size | LR | Val Acc | Test Acc | Macro F1 | Edge Latency (ms) | Artifact Path | Notes / Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `EXP-000` | 2026-10-28 | Team | Phase 0 Baseline Checks | 42 | — | — | — | — | — | — | — | — | Foundation established; 8 passing unit tests. |
| `EXP-001-SMOKE` | 2026-10-29 | Member 1 (`pauldeep1212`) | Custom CNN Smoke Verification | 42 | 1 | 3 | 1e-3 | 11.1% | — | — | 4.2ms | `tests/fixtures/smoke_test_cnn_best.keras` | 18 passing tests; verified checkpoint saving, reloading, and determinism. |
| `EXP-001` | 2026-11-04 | Member 1 | Custom CNN (From Scratch) | 42 | 30 | 32 | 5e-4 | 42.13% | 40.81% | 0.3474 | 32.37ms | `artifacts/models/custom_cnn_best.keras` | Baseline evaluation on held-out test split (N=713). |
| `EXP-002` | 2026-11-04 | Member 2 | MobileNetV2 (Stage A Frozen) | 42 | 10 | 32 | 1e-3 | 58.29% | — | — | — | `artifacts/models/mobilenetv2_p1.keras` | Pre-trained ImageNet feature extraction backbone. |
| `EXP-003` | 2026-11-04 | Member 2 | MobileNetV2 (Stage B Fine-Tuned) | 42 | 6 | 32 | 5e-5 | 61.66% | 61.85% | 0.5826 | 151.96ms | `artifacts/models/mobilenetv2_best.keras` | Fine-tuned from layer 100 with frozen BatchNorm. +21.04% acc over baseline. |
| `EXP-004-FP32` | 2026-11-04 | Member 2 | MobileNetV2 TFLite Standard FP32 | 42 | — | 1 | — | — | 61.85% | 0.5826 | 7.67ms | `artifacts/models/mobilenetv2_fp32.tflite` | 9.72 MB (64% size reduction, 19.8x speedup over Keras). |
| `EXP-004-DYN` | 2026-11-04 | Member 2 | MobileNetV2 TFLite Dynamic INT8 | 42 | — | 1 | — | — | 60.17% | 0.5623 | 88.24ms | `artifacts/models/mobilenetv2_dynamic_range.tflite` | 2.71 MB (90% size reduction!), mobile/desktop CPU target. |
| `EXP-004-FP16` | 2026-11-04 | Member 2 | MobileNetV2 TFLite Float16 | 42 | — | 1 | — | — | 62.13% | 0.5875 | 7.66ms | `artifacts/models/mobilenetv2_float16.tflite` | 4.90 MB (81.8% size reduction, top test accuracy). |

---

## Detailed Experiment Reports

### Experiment ID: EXP-001 (Custom CNN Baseline)
- **Date:** 2026-11-04
- **Lead:** Member 1
- **Architecture:** 4 Conv2D-BatchNorm-Mish-MaxPool blocks + GAP + Dense(128) + Dense(9, Softmax)
- **Parameters:** 491,721 (5.72 MB)
- **Held-Out Test Results (N=713):**
  - Test Accuracy: 40.81%
  - Macro Precision: 0.4399
  - Macro Recall: 0.4124
  - Macro F1-Score: 0.3474 (agrees with mean of per-class F1 = 0.3474)
  - Weighted F1-Score: 0.3334
  - CPU Median Latency (4 threads): 32.37 ms (30.90 FPS)
- **Artifacts:**
  - `artifacts/models/custom_cnn_best.keras`
  - `results/figures/custom_cnn_confusion_matrix.png`
  - `results/metrics/custom_cnn_classification_report.csv`

### Experiment ID: EXP-002 & EXP-003 (MobileNetV2 Transfer Learning)
- **Date:** 2026-11-04
- **Lead:** Member 2
- **Architecture:** MobileNetV2 (ImageNet) + GAP + Dense(256, Mish, BN, Dropout 0.3) + Dense(9, Softmax)
- **Parameters:** 2,589,257 (26.97 MB)
- **Stage A (Backbone Frozen):** 10 epochs, Adam lr=1e-3, Val Loss: 1.2588, Val Acc: 58.29%
- **Stage B (Fine-Tuning from layer 100):** Early stopped at epoch 6, Adam lr=5e-5, Val Loss: 1.1893, Val Acc: 61.66%
- **Held-Out Test Results (N=713):**
  - Test Accuracy: 61.85% (+21.04% vs baseline)
  - Macro Precision: 0.7188 (+0.2789 vs baseline)
  - Macro Recall: 0.6147 (+0.2023 vs baseline)
  - Macro F1-Score: 0.5826 (+0.2352 vs baseline, agrees with mean of per-class F1 = 0.5826)
  - Weighted F1-Score: 0.6036 (+0.2702 vs baseline)
  - CPU Median Latency (4 threads): 151.96 ms (6.58 FPS)
- **Artifacts:**
  - `artifacts/models/mobilenetv2_p1.keras`
  - `artifacts/models/mobilenetv2_best.keras`
  - `artifacts/models/mobilenetv2_metadata.json`
  - `results/figures/mobilenetv2_training_curves.png`
  - `results/figures/mobilenetv2_confusion_matrix.png`
  - `results/metrics/mobilenetv2_classification_report.csv`

### Experiment ID: EXP-004 (Edge Optimization & Quantization)
- **Date:** 2026-11-04
- **Lead:** Member 2 & Member 1
- **Calibration Split:** `train_manifest.csv` exclusively (0 samples from test split)
- **Tested Target:** x86_64 CPU (Windows 11, AVX2/FMA, 4 threads, TFLite XNNPACK delegate)
- **Controlled Test Evaluation (N=713):**
  - Original Keras: 26.97 MB, 61.85% Acc, 0.5826 F1, 151.96 ms (6.58 FPS)
  - TFLite FP32: 9.72 MB (-64.0%), 61.85% Acc, 0.5826 F1, 7.67 ms (130.44 FPS)
  - TFLite Dynamic Range INT8: 2.71 MB (-90.0%), 60.17% Acc, 0.5623 F1, 88.24 ms (11.33 FPS)
  - TFLite Float16: 4.90 MB (-81.8%), 62.13% Acc, 0.5875 F1, 7.66 ms (130.58 FPS)
- **Artifacts:**
  - `artifacts/models/mobilenetv2_fp32.tflite`
  - `artifacts/models/mobilenetv2_dynamic_range.tflite`
  - `artifacts/models/mobilenetv2_float16.tflite`
  - `results/metrics/tflite_optimization_comparison.csv`
  - `results/benchmarks/latency_benchmarks.json`
  - `results/benchmarks/latency_benchmarks.csv`
- **Artifacts:**
  - `artifacts/models/mobilenetv2_fp32.tflite`
  - `artifacts/models/mobilenetv2_dynamic_range.tflite`
  - `artifacts/models/mobilenetv2_float16.tflite`
  - `results/metrics/tflite_optimization_comparison.csv`
  - `results/benchmarks/latency_benchmarks.json`
  - `results/benchmarks/latency_benchmarks.csv`

---

## Experiment Log Entry Template

When executing a new experiment, copy the template below and append a new section:

```markdown
### Experiment ID: EXP-XXX

- **Date:** YYYY-MM-DD
- **Author & Branch:** <Name> (`feature/<branch-name>`)
- **Objective:** Brief description of the experiment objective (e.g., testing data augmentation impact).
- **Configuration Overrides:**
  - `epochs`: 30
  - `learning_rate`: 0.0005
  - `batch_size`: 32
  - `augmentation`: [RandomFlip, RandomRotation, RandomZoom]
- **Results:**
  - Training Loss / Accuracy: 0.21 / 92.4%
  - Validation Loss / Accuracy: 0.35 / 88.1%
  - Test Accuracy: 87.5%
  - Macro F1: 0.868
  - Latency (CPU / GPU): 34ms / 8ms
- **Saved Artifacts:**
  - Model weights: `artifacts/models/exp_xxx.keras`
  - Confusion Matrix: `results/figures/exp_xxx_confusion_matrix.png`
  - Classification Report: `results/metrics/exp_xxx_report.csv`
- **Observations & Insights:**
  - Key findings, error patterns, confusion between specific classes (e.g. Paper vs. Cardboard).
- **Follow-up Actions:**
  - Recommended next steps for subsequent iterations.
```
