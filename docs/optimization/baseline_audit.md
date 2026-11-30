# EcoLens AI 2.0 — Stage A: Baseline Audit Report

**Audit Date:** 2026-11-30  
**Course:** CS3202 Deep Learning, Semester V  
**Repository:** `c:\DL_PROJECT` (Git branch: `main`, clean working tree at audit start)  
**Environment:** Windows 10/11 (`win32`), Python `3.10.11`, TensorFlow `2.15.1`, pytest `9.2.0`

---

## 1. Executive Summary

This audit inspects the existing **EcoLens AI** codebase, dataset manifests, saved model checkpoints, evaluation metrics, explainability pipeline, TFLite benchmarks, Streamlit application, and automated test suite prior to executing any EcoLens AI 2.0 optimization experiments.

**Key Findings:**
- **Baseline Integrity:** Data splitting (`train`/`val`/`test`) is strictly stratified and leak-free across **4,752 valid RGB images** (`3,327` train / `712` val / `713` test). All 43 existing unit and integration tests pass.
- **Severe Undertraining in MobileNetV2 Baseline:** Although `configs/config.yaml` specifies 15 Stage 1 epochs + 15 Stage 2 epochs, `artifacts/models/mobilenetv2_metadata.json` and `results/metrics/mobilenetv2_history.json` reveal the saved model was trained for only **6 epochs total** (4 Stage 1 + 2 Stage 2, 353.78s), stopping while validation loss was still falling (`1.5139 -> 1.1893`).
- **Custom CNN Class Collapse:** The baseline Custom CNN (`40.81%` test accuracy) exhibits complete collapse on `Metal` (`0.0000` precision/recall/F1 across 119 test samples) and oscillating validation loss (`1.7516` to `3.1245`).
- **Food Organics Recall Deficit:** MobileNetV2 achieves `1.0000` precision but only `0.0328` recall (`2/61` correct; `33` misclassified as `Miscellaneous Trash`, `25` as `Vegetation`, `1` as `Plastic`).
- **Metric & UI Discrepancies Found:** Several hardcoded text blocks in `src/ecolens/app/pages.py` and one row in `results/metrics/tflite_optimization_comparison.json` contain stale figures that do not match `results/metrics/mobilenetv2_test_metrics.json`.

---

## 2. Repository & Architecture Inventory

| Area | Inspected Files / Directories | Observations |
|---|---|---|
| **Configuration** | `configs/config.yaml`, `src/ecolens/utils/config.py`, `src/ecolens/utils/paths.py` | Centralized YAML config with canonical 9-class index mapping, paths, hyperparameters, and random seed `42`. |
| **Data & Manifests** | `data/raw/realwaste/`, `data/manifests/*.csv`, `dataset_inventory.json`, `split_summary.json` | 4,752 RGB images (`524x524`), 0 corrupt, 0 exact/near duplicates. Stratified 70/15/15 split. |
| **Data Pipeline** | `src/ecolens/training/dataset.py`, `src/ecolens/data/splitting.py` | `tf.data` pipeline with `bilinear` resize to `224x224`, `[0, 1]` rescaling for Custom CNN, `[-1, 1]` scaling for MobileNetV2. Training-only augmentation (`RandomFlip`, `RandomRotation`, `RandomZoom`, `RandomContrast`). |
| **Model Architectures** | `src/ecolens/models/custom_cnn.py`, `src/ecolens/models/mobilenet.py` | Custom CNN (`491,721` params, 4 Conv-BN-ReLU-Pool blocks + GAP + Dense(256, 128)). MobileNetV2 (`2,589,257` params, ImageNet backbone + GAP + Dense(256) + BN + Dropout(0.3) + Dense(9)). |
| **Saved Checkpoints** | `artifacts/models/*.keras`, `*.tflite`, `*_metadata.json` | Original checkpoints preserved: `custom_cnn_best.keras` (5.72 MB), `mobilenetv2_p1.keras` (12.92 MB), `mobilenetv2_best.keras` (26.97 MB), plus FP32, Float16, and Dynamic-Range INT8 TFLite files. |
| **Evaluation Outputs** | `results/metrics/*`, `results/figures/*`, `results/benchmarks/*` | Saved classification reports, test metrics JSONs, confusion matrices, `test_predictions.csv`, and CPU latency benchmarks. |
| **Explainability** | `src/ecolens/explainability/gradcam.py` | `GradCAMExplainer` handles nested `mobilenetv2_backbone` via dynamic sub-model graph reconstruction. |
| **Inference & App** | `app.py`, `src/ecolens/inference/predict.py`, `src/ecolens/app/*.py` | 4-page Streamlit app (Home, Classification & Assistant, Model Comparison, Transparency & Model Card) + deterministic 9-class recycling rules in `recommendations.py`. |
| **Test Suite** | `tests/test_*.py` (7 test files) | `43 passed in 107.50s` (`pytest -q`). |

---

## 3. Dataset, Split Integrity & Class Distribution

Verified directly against `data/manifests/dataset_inventory.json`, `data/manifests/split_summary.json`, and programmatic overlap checks across `train_manifest.csv`, `val_manifest.csv`, and `test_manifest.csv`:

- **Total Valid Images:** `4,752` (`524x524` RGB, `0` corrupt, `0` exact/near duplicates).
- **Split Counts:**
  - `train_manifest.csv`: **3,327** (`70.01%`)
  - `val_manifest.csv`: **712** (`14.98%`)
  - `test_manifest.csv`: **713** (`15.00%`)
- **Overlap Verification:**
  - Train ∩ Val = `0`
  - Train ∩ Test = `0`
  - Val ∩ Test = `0`
- **Sample Test Images Check (`pages.py`):** All 9 filenames in `SAMPLE_TEST_IMAGES` were verified to belong strictly to `test_manifest.csv`.

### Per-Class Distribution (Imbalance Ratio: `921 / 318 = 2.90x`)

| Class | Index | Train | Val | Test | Total | Share |
|---|---:|---:|---:|---:|---:|---:|
| Cardboard | 0 | 323 | 69 | 69 | 461 | 9.70% |
| Food Organics | 1 | 288 | 62 | 61 | 411 | 8.65% |
| Glass | 2 | 294 | 63 | 63 | 420 | 8.84% |
| Metal | 3 | 553 | 118 | 119 | 790 | 16.62% |
| Miscellaneous Trash | 4 | 346 | 74 | 75 | 495 | 10.42% |
| Paper | 5 | 350 | 75 | 75 | 500 | 10.52% |
| Plastic | 6 | 645 | 138 | 138 | 921 | 19.38% |
| Textile Trash | 7 | 223 | 48 | 47 | 318 | 6.69% |
| Vegetation | 8 | 305 | 65 | 66 | 436 | 9.18% |
| **Total** | — | **3,327** | **712** | **713** | **4,752** | **100.0%** |

---

## 4. Baseline Model Results (Traced to Saved Outputs)

### 4.1 Overall Comparison (`results/metrics/model_comparison.csv`)

| Metric | Custom CNN Baseline | MobileNetV2 Transfer | Delta |
|---|---:|---:|---:|
| Test Accuracy | 40.81% | **61.85%** | +21.04% |
| Macro Precision | 0.4399 | **0.7188** | +0.2789 |
| Macro Recall | 0.4124 | **0.6147** | +0.2023 |
| Macro F1-Score | 0.3474 | **0.5826** | +0.2352 |
| Weighted F1-Score | 0.3334 | **0.6036** | +0.2702 |
| Parameters | 491,721 | 2,589,257 | +2,097,536 |
| File Size | 5.72 MB | 26.97 MB | +21.25 MB |

*Macro F1 consistency check:* The arithmetic mean of the 9 per-class F1 scores in `results/metrics/mobilenetv2_test_metrics.json` is `0.5826`, matching the reported `macro_f1` (`0.5826`).

### 4.2 Per-Class Performance (`custom_cnn_test_metrics.json` & `mobilenetv2_test_metrics.json`)

| Class | Support | Custom CNN F1 | MobileNetV2 Precision | MobileNetV2 Recall | MobileNetV2 F1 |
|---|---:|---:|---:|---:|---:|
| Cardboard | 69 | 0.2913 | 0.8600 | 0.6232 | 0.7227 |
| **Food Organics** | **61** | **0.1714** | **1.0000** | **0.0328** | **0.0635** |
| Glass | 63 | 0.6355 | 0.8235 | 0.4444 | 0.5773 |
| Metal | 119 | 0.0000 | 0.7931 | 0.5798 | 0.6699 |
| Miscellaneous Trash | 75 | 0.0260 | 0.3429 | 0.6400 | 0.4465 |
| Paper | 75 | 0.3823 | 0.8980 | 0.5867 | 0.7097 |
| Plastic | 138 | 0.5121 | 0.7153 | 0.7101 | 0.7127 |
| Textile Trash | 47 | 0.3826 | 0.5513 | 0.9149 | 0.6880 |
| Vegetation | 66 | 0.7251 | 0.4853 | 1.0000 | 0.6535 |

**MobileNetV2 Confusion Matrix Row for `Food Organics` (61 test images):**
- Predicted `Food Organics`: **2** (3.28%)
- Predicted `Miscellaneous Trash`: **33** (54.10%)
- Predicted `Vegetation`: **25** (40.98%)
- Predicted `Plastic`: **1** (1.64%)

### 4.3 TFLite & Latency Benchmarks (`results/metrics/tflite_optimization_comparison.json` & `results/benchmarks/latency_benchmarks.csv`)

Measured on Windows x86_64 CPU, 4 threads, batch size 1, `[224, 224, 3]` float32, 10 warmup + 100 timed runs:

| Variant | File Size | Size Reduction | Median Latency (ms) | Throughput (FPS) | Reported Test Acc | Reported Macro F1 |
|---|---:|---:|---:|---:|---:|---:|
| Custom CNN (Keras FP32) | 5.72 MB | — | 32.37 ms | 30.90 FPS | 40.81% | 0.3474 |
| MobileNetV2 (Keras FP32) | 26.97 MB | 0.0% | 151.96 ms | 6.58 FPS | 61.85%* | 0.5826* |
| MobileNetV2 TFLite FP32 | 9.72 MB | 64.0% | 7.67 ms | 130.44 FPS | 61.85% | 0.5826 |
| MobileNetV2 TFLite FP16 | 4.90 MB | 81.8% | 7.66 ms | 130.58 FPS | 62.13% | 0.5875 |
| MobileNetV2 TFLite Dynamic INT8 | 2.71 MB | 90.0% | 88.24 ms | 11.33 FPS | 60.17% | 0.5623 |

*\*Note: `tflite_optimization_comparison.json` incorrectly lists the Keras baseline row as `60.17% / 0.5623`, which conflicts with `mobilenetv2_test_metrics.json` (`61.85% / 0.5826`).*

---

## 5. Audit Findings: Strengths, Weaknesses, Reproducibility & Leakage Risks

### 5.1 Existing Strengths
1. **Strict Split Hygiene:** Zero sample overlap between `train`, `val`, and `test` manifests; deduplicated at acquisition; `SAMPLE_TEST_IMAGES` strictly drawn from `test`.
2. **Modular Package Layout:** Clean separation between data, models, training, evaluation, explainability, optimization, inference, and Streamlit UI.
3. **Resilient Inference & UI:** Defensive image validation (`validate_uploaded_image`), nested-backbone Grad-CAM resolution, and 43 passing automated tests.
4. **Transparent Documentation:** Honest reporting of limitations rather than hiding poor `Food Organics` recall.

### 5.2 Existing Weaknesses
1. **Severe Undertraining of MobileNetV2:** Trained for only 4 + 2 = 6 epochs (validation loss still decreasing at epoch 6: `1.1893`).
2. **Food Organics Recall Collapse (3.28%):** Model over-predicts `Miscellaneous Trash` (33/61) and `Vegetation` (25/61) for food waste.
3. **Uncalibrated Softmax Probabilities:** No temperature scaling or calibration metrics (NLL, Brier score, ECE, reliability diagram); the `0.50` threshold in `config.yaml` is heuristic rather than empirically calibrated on validation data.
4. **No Full-Integer INT8 Model:** Only Dynamic-Range INT8 exists; full-integer INT8 (with integer I/O tensors for microcontrollers) is not yet evaluated.
5. **UI & UX Gaps:** No `st.camera_input` live capture, no regional recycling selector (India wet/dry/hazardous vs. Australia/USA/EU), no SHAP demonstration, and no CS3202 educational syllabus module.
6. **Stale Hardcoded Numbers in UI:** `src/ecolens/app/pages.py` (lines 619–623) cites stale numbers (`45 Vegetation / 13 Misc Trash`, Cardboard F1 `0.7431`, Glass F1 `0.6970`) instead of reading dynamically from `mobilenetv2_test_metrics.json` (`33 Misc Trash / 25 Vegetation / 1 Plastic`, Cardboard F1 `0.7227`, Glass F1 `0.5773`).

### 5.3 Reproducibility & Configuration Drift Problems
1. **Config vs. Executed Checkpoint Mismatch:** `configs/config.yaml` lists `phase1.epochs: 15`, `phase2.epochs: 15`, and `last_conv_layer: "Conv_1"`, whereas `mobilenetv2_metadata.json` records `4 + 2 = 6` epochs and `GradCAMExplainer` targets `out_relu`.
2. **Filename Heuristic for Preprocessing:** `WastePredictor.preprocess_image()` (`src/ecolens/inference/predict.py:109`) uses `"custom_cnn" in self.model_path.name.lower()` to decide between `[0, 1]` and `[-1, 1]` normalization. Any new experiment checkpoint whose filename lacks `"custom_cnn"` silently receives MobileNetV2 `[-1, 1]` scaling.
3. **TFLite Comparison Table Discrepancy:** `tflite_optimization_comparison.json` records `60.17%` for Keras baseline instead of `61.85%`.
4. **Inventory Artifact:** `dataset_inventory.json` lists `"unexpected_classes": ["realwaste-main"]` from scanning `data/raw/realwaste`.

### 5.4 Potential Data Leakage Risks (Guarded Against in 2.0)
- **Current Status:** No train/val/test overlap exists in `data/manifests/`.
- **Future Risks to Prevent:**
  1. Computing `class_weight` using full dataset or validation/test counts instead of `train_manifest.csv` only.
  2. Fitting Temperature Scaling ($T$) on `test_manifest.csv` instead of `val_manifest.csv`.
  3. Generating Full-Integer INT8 representative calibration datasets from `val` or `test` instead of `train_manifest.csv`.
  4. Tuning optimizers, LR schedules, or regularization using test-set accuracy instead of validation metrics.

---

## 6. Highest-Priority Improvements (Roadmap for Stages B–J)

1. **Stage B (Training Pipeline & Food Organics):** Run controlled experiments on `train`/`val` only comparing optimizers (SGD, Momentum, Nesterov, AdaGrad, AdaDelta, RMSprop, Adam), LR schedules (Fixed, Step, Exponential, ReduceLROnPlateau, Cosine), regularization (L1, L2, Dropout, EarlyStopping, Augmentation), and `Food Organics` interventions (train-only class weights, targeted augmentation, focal loss) in isolated experiment directories.
2. **Stage C (Model Selection & Untouched Test Evaluation):** Select the best candidate on validation Macro F1 / Food Organics recall, then evaluate once on the untouched `test_manifest.csv` (preserving all original baselines).
3. **Stage D (Calibration & Uncertainty):** Fit Temperature Scaling strictly on `val_manifest.csv` logits, report NLL / Brier / ECE + reliability diagram, and empirically justify the low-confidence threshold.
4. **Stage E (Explainable AI):** Refine Grad-CAM controls and add a practical, lightweight SHAP demonstration with clear interpretive caveats.
5. **Stage F (Deployment Optimization):** Add Full-Integer INT8 TFLite conversion (calibrated on `train_manifest.csv`), verify integer I/O tensors and ops, and fix the Keras baseline discrepancy in deployment reporting.
6. **Stage G–H (App Upgrade & CS3202 Syllabus):** Add `st.camera_input`, regional recycling selector (India, Australia, USA, EU), dynamic metric rendering (removing stale hardcoded text in `pages.py`), and CS3202 Modules 1–5 educational material.
7. **Stage I–J (Tests & Deliverables):** Expand unit/integration tests and complete all `docs/optimization/*.md` deliverables and team contribution plans.
