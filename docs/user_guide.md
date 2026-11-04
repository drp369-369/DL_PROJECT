# EcoLens AI — User Operational Guide

**Course:** CS3202 Deep Learning, Semester V  
**Project:** EcoLens AI — Explainable Smart Waste Classification and Intelligent Recycling Assistant  
**Release:** Phase 4 Final Submission

---

## 1. System Overview

EcoLens AI is an interactive computer vision application that classifies household and commercial waste items into 9 standard disposal categories using deep transfer learning. It augments raw classification with visual explainability via Gradient-weighted Class Activation Mapping (Grad-CAM) and actionable municipal recycling guidance.

The application is built with **Streamlit** and can execute both full TensorFlow Keras models and optimized **TensorFlow Lite (TFLite)** edge binaries.

---

## 2. Installation and Environment Setup

### Prerequisites
- **Operating System:** Windows 10/11, Ubuntu 20.04+, or macOS
- **Python:** Version 3.10.x (Recommended: 3.10.11)
- **RAM:** Minimum 8 GB (16 GB recommended)
- **Disk Space:** 5 GB free disk space (for models and dataset)

### Step-by-Step Setup

1. **Clone or Navigate to the Repository:**
   ```bash
   cd c:\DL_PROJECT
   ```

2. **Activate the Virtual Environment:**
   - On Windows (PowerShell):
     ```powershell
     .\.venv\Scripts\Activate.ps1
     ```
   - On Linux / macOS:
     ```bash
     source .venv/bin/activate
     ```

3. **Verify Dependencies:**
   Ensure `tensorflow-intel==2.15.1`, `streamlit==1.35.0`, and `protobuf==4.25.9` are installed:
   ```bash
   python -c "import streamlit, tensorflow; print('Streamlit:', streamlit.__version__, 'TF:', tensorflow.__version__)"
   ```

---

## 3. Launching the Streamlit Application

Run the following command from the project root directory:

```bash
streamlit run app.py
```

Upon startup, Streamlit will display local and network URLs:
```text
  You can now view your Streamlit app in your browser.

  Local URL: http://localhost:8501
  Network URL: http://192.168.x.x:8501
```

Open `http://localhost:8501` in any standard web browser (Chrome, Firefox, Edge, or Safari).

---

## 4. Application Navigation & Walkthrough

The application consists of four primary navigation tabs accessible via the sidebar:

### Tab 1: 🏠 Home & Overview
- **Purpose:** Introduces the project background, environmental motivation, the 9 RealWaste categories, and the deep learning methodology.
- **Key Features:**
  - Executive metric badges (Accuracy: 61.85%, Latency: 7.66 ms, INT8 compression: -90.0%).
  - RealWaste taxonomy cards explaining each material stream.
  - High-level technical overview of transfer learning, Grad-CAM, and edge quantization.

### Tab 2: ♻️ Waste Classification & Assistant
- **Purpose:** The primary interactive testing and recycling assistance interface.
- **Operational Workflow:**
  1. **Select Model Variant:** Expand *Inference Engine & Model Configuration* to toggle between:
     - `MobileNetV2 Transfer Learning (Keras)` (Recommended, 61.85% test accuracy, supports Grad-CAM).
     - `Custom CNN Baseline (Keras)` (40.81% test accuracy, supports Grad-CAM).
     - `MobileNetV2 TFLite (Float16 Edge Model)` (7.66 ms CPU latency, 4.90 MB).
     - `MobileNetV2 TFLite (Dynamic INT8 Edge Model)` (2.71 MB, 90% size reduction).
     - `MobileNetV2 TFLite (FP32 Baseline)` (7.67 ms CPU latency, 9.72 MB).
  2. **Select Image Input:**
     - **Option A (User Upload):** Drag and drop a photograph of a waste item (`.jpg`, `.jpeg`, `.png`, up to 10 MB).
     - **Option B (Benchmark Sample):** Select from pre-loaded representative samples across all 9 RealWaste classes from the held-out test split.
  3. **Inspect Predictions:**
     - Predicted class banner color-coded by confidence (Green: $\ge 70\%$, Amber: $50-70\%$, Red: $< 50\%$).
     - Top-3 candidate probability bar chart.
     - Expandable full 9-class probability distribution.
  4. **Review Recycling Advice:**
     - **Primary Disposal Bin:** Direct bin assignment (e.g. Yellow Commingled, Green FOGO, Red Landfill).
     - **Preparation Checklist:** Practical preparation steps (rinsing, flattening, tape removal).
     - **Contamination Warnings:** Critical errors to avoid (e.g. greasy pizza boxes in cardboard, soft plastic in yellow bins).
     - **Environmental Benefit:** Lifecycle carbon and energy savings summary.
     - **Municipal Disclaimer:** Clarification that regional local laws supersede advisory rules.
  5. **Explainability with Grad-CAM (Keras models only):**
     - Check *Generate Grad-CAM Visual Attribution Heatmap*.
     - Choose target class (predicted or counterfactual) to explore network focus.
     - Select colormap (`jet`, `viridis`, `magma`, `inferno`) and adjust opacity slider.
     - View 3-panel side-by-side comparison (Original, Heatmap, Superimposed Overlay).
  6. **Export Audit Record:** Click *Download Prediction Summary (JSON)* to save an auditable JSON record of the inference result.

### Tab 3: 📊 Model Comparison & Benchmarks
- **Purpose:** Transparent comparative analysis of Custom CNN vs MobileNetV2.
- **Key Features:**
  - Macro metrics table (Accuracy, Macro Precision/Recall/F1, Weighted F1, Model Size).
  - Per-class metrics table highlighting differences across all 9 classes.
  - Critical audit notice on the Food Organics recall deficit (3.28% recall vs 1.0000 precision).
  - CPU latency benchmark table (4 worker threads, 100 iterations) across all 5 models.
  - Interactive normalized confusion matrices.

### Tab 4: 📜 Transparency & Model Card
- **Purpose:** Academic documentation of dataset provenance, preprocessing contracts, ethical considerations, and out-of-scope applications.

---

## 5. Troubleshooting & FAQ

| Issue | Root Cause | Solution |
|---|---|---|
| `AttributeError: 'MessageFactory' object has no attribute 'GetPrototype'` | Incompatible Protobuf version with TensorFlow 2.15. | Ensure `protobuf==4.25.9` is installed. Run `pip install "protobuf<5,>=3.20.3"`. |
| App crashes on file upload with `UnidentifiedImageError` | Uploaded file is corrupt or has an unsupported format. | Upload standard non-corrupted `.jpg` or `.png` files under 10 MB. |
| Grad-CAM options are greyed out or unavailable | Active model is a TFLite file. | Grad-CAM requires gradient backpropagation via Keras. Switch active model to `MobileNetV2 (Keras)` or `Custom CNN (Keras)`. |
| Inference latency is high during the very first run | Model graph compilation and initial tensor allocation. | Subsequent predictions benefit from cached models (`@st.cache_resource`) and run in milliseconds. |
| Browser does not open automatically | Streamlit executed in headless or container mode. | Manually navigate to `http://localhost:8501` in your browser. |

