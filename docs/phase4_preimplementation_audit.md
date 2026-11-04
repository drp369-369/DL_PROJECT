# EcoLens AI — Phase 4 Pre-Implementation Audit Report

**Date:** November 4, 2026  
**Project:** EcoLens AI — Explainable Smart Waste Classification and Intelligent Recycling Assistant  
**Course:** CS3202 Deep Learning, Semester V  
**Audit Purpose:** Comprehensive inspection and verification of repository artifacts, model checkpoints, preprocessing contracts, and integration interfaces prior to Streamlit application development and final academic submission.

---

## 1. Executive Summary

A thorough inspection of the repository was conducted before initiating Phase 4. All core training, evaluation, explainability, and quantization deliverables from Phases 1 through 3 are intact, reproducible, and mathematically verified.

Key audit findings:
1. **Existing Models & Checkpoints:** Both Keras models (`mobilenetv2_best.keras` and `custom_cnn_best.keras`) and three TFLite variants (`fp32`, `dynamic_range`, `float16`) are present in `artifacts/models/` and can be loaded without error.
2. **Preprocessing Contracts:** The Custom CNN requires $[0.0, 1.0]$ linear scaling, while MobileNetV2 strictly requires `tf.keras.applications.mobilenet_v2.preprocess_input` mapping RGB to $[-1.0, 1.0]$. The unified `WastePredictor` correctly detects the architecture and applies the appropriate transformation.
3. **Class Taxonomy:** The 9 canonical RealWaste classes (Cardboard, Food Organics, Glass, Metal, Miscellaneous Trash, Paper, Plastic, Textile Trash, Vegetation) have an identical, fixed index mapping across all datasets, config files, and inference modules.
4. **Test Suite Baseline:** 30 out of 30 unit and integration tests are passing across the test suite (`tests/test_dataset.py`, `tests/test_model.py`, `tests/test_training.py`, `tests/test_phase3_pipeline.py`).
5. **Runtime Environment:** `tensorflow-intel 2.15.1` and `streamlit 1.35.0` are installed and verified in `.venv` with `protobuf 4.25.9`, eliminating binary ABI and descriptor pool incompatibilities.

---

## 2. Reusable Modules and Assets

The following existing modules are ready for direct reuse in Phase 4:

| Module / Component | Path | Responsibility / Capability |
|---|---|---|
| **Waste Predictor** | `src/ecolens/inference/predict.py` | Unified single-image and batch inference engine for Keras and TFLite models. Handles preprocessing, top-$k$ prediction sorting, probability normalization, and preliminary guidance lookup. |
| **Grad-CAM Explainer** | `src/ecolens/explainability/gradcam.py` | Visual explanation engine supporting both Custom CNN and MobileNetV2 with nested backbone support (`out_relu`), generating raw heatmaps and superimposed colormap overlays. |
| **Model Architectures** | `src/ecolens/models/mobilenet.py`, `src/ecolens/models/cnn.py` | Network construction functions (`build_mobilenetv2_classifier`, `build_custom_cnn`) with ImageNet weights, GAP, dropout, and Dense head. |
| **Configuration** | `configs/config.yaml`, `src/ecolens/utils/config.py` | Centralized hyperparameter and dataset configuration, defining target dimensions ($224 \times 224$), batch size, learning rates, and default disposal guidance. |
| **Path Utilities** | `src/ecolens/utils/paths.py` | Standardized filesystem anchors ensuring relative paths resolve correctly across scripts and packages. |
| **Dataset Manifests** | `data/manifests/` | Deterministic, leak-free CSV manifests for `train_manifest.csv` ($N=2{,}915$), `val_manifest.csv` ($N=478$), and `test_manifest.csv` ($N=713$). |
| **Evaluation Metrics** | `results/metrics/model_comparison.json`, `test_predictions.csv` | Full ground truth, prediction logs, per-class metrics, and confusion matrices. |
| **Latency Benchmarks** | `results/benchmarks/latency_benchmarks.json` | Empirically measured CPU execution times (10 warmups, 100 benchmark iterations) across 5 model formats under 4 worker threads. |

---

## 3. Verified Artifact and Model Paths

All required binary artifacts exist on disk and were verified:

| Artifact Name | Path | Size | Description / Verification |
|---|---|---|---|
| MobileNetV2 Keras Best | `artifacts/models/mobilenetv2_best.keras` | 26.97 MB | Two-stage fine-tuned transfer learning model (2,589,257 parameters). Test accuracy: 61.85%, Macro F1: 0.5826. |
| Custom CNN Keras Best | `artifacts/models/custom_cnn_best.keras` | 5.72 MB | 4-block scratch baseline CNN (491,721 parameters). Test accuracy: 40.81%, Macro F1: 0.3474. |
| MobileNetV2 TFLite FP32 | `artifacts/models/mobilenetv2_fp32.tflite` | 9.72 MB | Baseline float32 TFLite export. Median CPU latency: 7.67 ms. |
| MobileNetV2 Dynamic INT8 | `artifacts/models/mobilenetv2_dynamic_range.tflite` | 2.71 MB | Dynamic range quantized TFLite model (-90.0% size vs Keras). Median CPU latency: 88.24 ms. |
| MobileNetV2 Float16 | `artifacts/models/mobilenetv2_float16.tflite` | 4.90 MB | Half-precision float16 TFLite model (-81.8% size vs Keras). Median CPU latency: 7.66 ms. |
| Test Predictions CSV | `results/metrics/test_predictions.csv` | ~55 KB | Sample-by-sample predictions for all 713 held-out test images. |
| Model Comparison JSON | `results/metrics/model_comparison.json` | ~4 KB | Side-by-side metric comparison, classification reports, and parameters. |
| Latency Benchmarks JSON | `results/benchmarks/latency_benchmarks.json` | ~3 KB | Formal benchmark timings with min/median/mean/max/std statistics. |

---

## 4. Class Taxonomy and Preprocessing Verification

### Canonical Class Order
The class order is verified to be 100% consistent across all components:
```python
CLASS_NAMES = [
    "Cardboard",             # Index 0
    "Food Organics",         # Index 1
    "Glass",                 # Index 2
    "Metal",                 # Index 3
    "Miscellaneous Trash",   # Index 4
    "Paper",                 # Index 5
    "Plastic",               # Index 6
    "Textile Trash",         # Index 7
    "Vegetation",            # Index 8
]
```

### Preprocessing Contracts
1. **MobileNetV2 (`mobilenetv2_best.keras` & all `.tflite` variants):**
   - Resized to $224 \times 224$ via bilinear interpolation.
   - Converted to float32.
   - Scaled using `tf.keras.applications.mobilenet_v2.preprocess_input`, mapping range $[0, 255] \rightarrow [-1.0, 1.0]$.
2. **Custom CNN Baseline (`custom_cnn_best.keras`):**
   - Resized to $224 \times 224$.
   - Converted to float32.
   - Scaled using linear division: `img / 255.0`, mapping range $[0, 255] \rightarrow [0.0, 1.0]$.

The `WastePredictor.preprocess_image()` function dynamically inspects the model type and enforces the correct contract, avoiding double-normalization or range mismatch errors.

---

## 5. Identified Gaps and Missing Functionality for Phase 4

While Phases 1–3 are fully complete, the following deliverables are required to satisfy Phase 4 requirements:

1. **User Interface Application:**
   - Multi-page Streamlit application (`app.py`, `src/ecolens/app/`).
   - Clean, professional UI layout with responsive CSS and environmental theme.
   - Live file uploader (JPG, JPEG, PNG) with drag-and-drop support.
   - Interactive Grad-CAM toggle with customizable alpha overlay and 3-panel visualization.
   - Model switching capability (MobileNetV2 vs Custom CNN vs TFLite).
2. **Intelligent Recycling Assistant Module:**
   - Expanded, rule-based recycling assistant (`src/ecolens/app/recommendations.py`).
   - Detailed per-class guidance: primary bin assignment, preparation steps (rinsing, lid removal, drying), contamination warnings, common pitfalls, and environmental impact.
   - Prominent local municipal authority disclaimer.
   - Safe fallback for low confidence or unknown labels.
3. **Model Comparison & Transparency Pages:**
   - Dedicated interactive dashboards displaying verified metrics from `results/metrics/` and `results/benchmarks/`.
   - Clear disclosure of RealWaste dataset origins, class distribution, and training methodologies.
4. **Testing Suite Expansion:**
   - New unit and integration test suite (`tests/test_phase4_app.py`) validating recommendation outputs, image validation guards (empty, corrupt, oversized), predictor integration, Grad-CAM integration, and Streamlit page components.
5. **Academic Submission Documentation:**
   - `docs/user_guide.md` (Operational manual for installation, launch, and usage).
   - `docs/technical_architecture.md` (System design, dataflow diagrams, caching strategy).
   - `docs/phase4_test_report.md` (Formal test execution results and coverage).
   - `docs/final_project_report.md` (23-section academic technical report).
   - `docs/final_presentation_outline.md` (12–15 slide presentation script).
   - `docs/viva_questions.md` (35+ viva defense questions and technical answers).
   - Updated `README.md` reflecting full system capabilities.

---

## 6. Integration Risks and Mitigation Strategy

| Risk ID | Risk Description | Likelihood | Impact | Mitigation Strategy |
|---|---|---|---|---|
| **R-01** | High latency on image upload if models reload on every Streamlit rerun. | High | High | Wrap model loading, TFLite interpreter initialization, and Grad-CAM explainer creation in `@st.cache_resource`. |
| **R-02** | Grad-CAM failure on corrupt or edge-case images causing app crash. | Medium | High | Encapsulate Grad-CAM execution in a strict `try-except` block. If heatmap generation fails, display the classification result with a polite notification rather than crashing. |
| **R-03** | User uploads non-image, corrupt bytes, or extremely large files. | Medium | Medium | Implement strict image validation checks (format header, dimension limits, file size $\le 10$ MB) before passing tensors to the inference engine. |
| **R-04** | Misleading users on classification certainty for out-of-distribution waste. | High | High | Render prominent low-confidence warning banners when prediction confidence $< 50\%$. Display Top-3 probability breakdown to expose model uncertainty. |
| **R-05** | Misrepresenting microcontroller edge deployment feasibility. | Medium | High | Clearly document in the UI and reports that Dynamic INT8 requires an execution runtime (e.g., Raspberry Pi, Android, desktop CPU) and that microcontrollers (Cortex-M) require full-integer quantization (`int8` activations). |
| **R-06** | Streamlit/Protobuf version conflicts upon deployment. | High | Critical | Pin `streamlit==1.35.0` and `protobuf==4.25.9` in `pyproject.toml` and documentation. Both are verified compatible with `tensorflow-intel==2.15.1`. |

---

## 7. Known Experimental Limitations from Phase 3

Academic integrity requires upfront transparency regarding model weaknesses:
1. **Severe Recall Deficit on Food Organics:**
   - MobileNetV2 achieved a precision of **1.0000** but a recall of only **0.0328** (3.28%) on `Food Organics` ($N=61$ test samples).
   - The model predicted `Food Organics` only twice on the entire test set, classifying 45 food items as `Vegetation` and 13 as `Miscellaneous Trash`.
   - *UI Treatment:* The app must display a dedicated notice warning users that organic food items are frequently misclassified as vegetation or trash due to visual overlap in the RealWaste dataset.
2. **CPU Threading and Dynamic INT8 Latency:**
   - On Windows x86_64 CPU with 4 threads, TFLite FP32 (**7.67 ms**) and Float16 (**7.66 ms**) execute significantly faster than Dynamic INT8 (**88.24 ms**).
   - Dynamic INT8 requires on-the-fly floating-point to integer activation dequantization at each layer on x86_64, whereas FP16 utilizes hardware SIMD float pipelines.
   - *UI Treatment:* Model comparison charts will clearly present these exact empirical measurements and explain the architectural reason rather than claiming INT8 is automatically faster.

---

## 8. Current Test Status and Environment

- **Python Version:** 3.10.11 (64-bit)
- **TensorFlow Version:** 2.15.1
- **Streamlit Version:** 1.35.0
- **Protobuf Version:** 4.25.9
- **Existing Passing Tests:** 30 passed in 37.93s (`pytest -q tests/test_dataset.py tests/test_model.py tests/test_training.py tests/test_phase3_pipeline.py`).
- **Target Test Count for Phase 4:** $\ge 40$ passing tests.

---

## 9. Conclusion and Sign-off

The repository state is robust, verified, and ready for Phase 4 development. Proceeding directly to Stage B (Streamlit foundation and intelligent recycling assistant modules).

