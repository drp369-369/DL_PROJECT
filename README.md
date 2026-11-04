# EcoLens AI: Explainable Smart Waste Classification & Intelligent Recycling Assistant

[![Python 3.10](https://img.shields.io/badge/python-3.10-blue.svg)](https://www.python.org/downloads/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15-orange.svg)](https://tensorflow.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.35-red.svg)](https://streamlit.io)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Tests: Passing](https://img.shields.io/badge/Tests-43%20Passed-brightgreen.svg)](tests/)

> **Course:** CS3202 Deep Learning — Semester V  
> **Institution:** Department of Computer Science & Engineering  
> **Repository:** `c:\DL_PROJECT` (EcoLens AI)  
> **Release:** Phase 4 Final Academic Submission

---

## 📌 Project Overview

**EcoLens AI** is an explainable, edge-deployable deep learning application designed to address municipal solid waste sorting challenges. Utilizing the benchmark **RealWaste** dataset ($N=4{,}106$ clean images), EcoLens AI classifies waste items across 9 canonical categories, provides visual model explainability via **Grad-CAM** activation mapping, quantizes neural networks with **TensorFlow Lite (TFLite)** for edge deployment, and delivers real-time municipal disposal advice via an interactive **Streamlit** web application.

### Canonical RealWaste Classes (9 Categories)
1. 📦 **Cardboard** — Yellow / Commingled Recycling (or Dedicated Blue Bin)
2. 🍎 **Food Organics** — Green / FOGO Compost Bin
3. 🍾 **Glass** — Yellow / Commingled Recycling (or Purple Glass Bin)
4. 🥫 **Metal** — Yellow / Commingled Recycling (Scrap Yard for Bulky Items)
5. 🗑️ **Miscellaneous Trash** — Red / General Residual Waste (Landfill)
6. 📄 **Paper** — Yellow / Commingled Recycling (Clean Dry Cellulose)
7. 🧴 **Plastic** — Yellow / Commingled Recycling (Rigid Polymers #1, #2, #5)
8. 👕 **Textile Trash** — Charity Clothing Drop-off / Dedicated Fabric Recycling
9. 🌿 **Vegetation** — Green / Garden Organics Bin

---

## 🚀 Quickstart: Launching the Streamlit Application

### 1. Activate Environment
```powershell
# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
```

### 2. Launch the Application
```bash
streamlit run app.py
```
Open `http://localhost:8501` in your browser.

### 3. Application Features
- **🏠 Home & Overview:** Problem motivation, RealWaste 9-class overview, architecture pipeline.
- **♻️ Waste Classification & Assistant:** Drag-and-drop image upload or benchmark sample picker, real-time prediction, top-3 candidates, Grad-CAM attribution heatmaps, actionable recycling advice, and JSON summary export.
- **📊 Model Comparison & Benchmarks:** Empirical side-by-side metric tables, Food Organics recall analysis, CPU latency benchmarks, and confusion matrices.
- **📜 Transparency & Model Card:** RealWaste dataset composition, preprocessing contracts, ethical constraints, and academic prototype disclaimers.

---

## 🔬 Controlled Empirical Evaluation Results

Both models were evaluated on the exact held-out test split of **713 images** across all 9 classes (strictly isolated from training and hyperparameter tuning):

| Metric | Custom CNN (Scratch Baseline) | MobileNetV2 (Transfer Learning) | Absolute Gain ($\Delta$) |
|---|:---:|:---:|:---:|
| **Test Accuracy** | 40.81% | **61.85%** | **+21.04%** |
| **Macro Precision** | 0.4399 | **0.7188** | +0.2789 |
| **Macro Recall** | 0.4124 | **0.6147** | +0.2023 |
| **Macro F1-Score** | 0.3474 | **0.5826** | **+0.2352** |
| **Weighted F1-Score** | 0.3334 | **0.6036** | +0.2702 |
| **Parameters** | 491,721 | 2,589,257 | +2,097,536 |
| **Model Size on Disk** | 5.72 MB | 26.97 MB | +21.25 MB |

*Note on Macro F1 Verification:* Macro F1 exactly matches the unweighted arithmetic mean of per-class F1 scores ($0.5826$), verified by automated test assertions.

### ⚠️ Critical Evaluation Finding
MobileNetV2 achieves **1.0000 Precision** but only **0.0328 Recall** (3.28%) on `Food Organics` ($N=61$). The network predominantly confuses food scraps with `Vegetation` (45 samples) and `Miscellaneous Trash` (13 samples) due to severe textural overlap and packaged food containers in the RealWaste dataset. EcoLens AI highlights this limitation transparently in the user interface.

---

## 🗜️ Edge Optimization & CPU Latency Benchmarks

Measured on Windows x86_64 CPU (4 worker threads, 10 warmup runs, 100 benchmark iterations, input shape `[1, 224, 224, 3]`):

| Model Variant | Format | Model Size | Size Reduction | Median Latency | P95 Latency | Throughput (FPS) |
|---|---|:---:|:---:|:---:|:---:|:---:|
| **Custom CNN** | Keras | 5.72 MB | Baseline | 32.37 ms | 36.21 ms | 30.90 FPS |
| **MobileNetV2** | Keras | 26.97 MB | Baseline | 151.96 ms | 158.40 ms | 6.58 FPS |
| **MobileNetV2 FP32** | TFLite | 9.72 MB | -64.0% | **7.67 ms** | 8.84 ms | **130.44 FPS** |
| **MobileNetV2 Float16** | TFLite | 4.90 MB | -81.8% | **7.66 ms** | 8.85 ms | **130.58 FPS** |
| **MobileNetV2 Dynamic INT8** | TFLite | **2.71 MB** | **-90.0%** | 88.24 ms | 94.10 ms | 11.33 FPS |

---

## 🧪 Automated Test Suite

All 43 unit and integration tests execute cleanly with 100% pass rate:

```bash
pytest -q
# Output: 43 passed in 63.44s
```

- `tests/test_config.py`: 2 passed
- `tests/test_custom_cnn.py`: 5 passed
- `tests/test_data_pipeline.py`: 5 passed
- `tests/test_imports.py`: 3 passed
- `tests/test_paths.py`: 3 passed
- `tests/test_phase3_pipeline.py`: 12 passed
- `tests/test_phase4_app.py`: 13 passed

---

## 📚 Complete Academic Documentation

All required academic deliverables for Semester V submission are available in `docs/`:

1. [User Operational Guide](docs/user_guide.md) — Installation, execution, and UI walkthrough.
2. [Technical Architecture](docs/technical_architecture.md) — Subsystem blueprints, sequence diagrams, and caching design.
3. [Phase 4 Test Report](docs/phase4_test_report.md) — Detailed automated test breakdown and quality gates.
4. [Final Academic Report](docs/final_project_report.md) — Comprehensive 23-section research paper with mathematics, citations, and error analyses.
5. [Viva Voce Q&A Guide](docs/viva_questions.md) — 35+ technical defense questions and detailed answers.
6. [Presentation Deck Outline](docs/final_presentation_outline.md) — 15-slide presentation script for final project defense.
7. [Team Responsibility Matrix](docs/phase4_team_task_matrix.md) — Task distribution and peer-review gates.
8. [Pre-Implementation Audit](docs/phase4_preimplementation_audit.md) — Initial artifact inspection and risk register.

---

## 👥 Team & Academic Provenance

**CS3202 Deep Learning — Semester V Project**  
- **Student Member 1:** Data Architect & Backend QA
- **Student Member 2:** ML & Optimization Engineer
- **Student Member 3:** Full-Stack Lead & UI/UX Engineer

*Academic Integrity Statement: All metrics, parameter counts, model sizes, latency benchmarks, and test results presented in this project are strictly genuine and derived from real execution on the repository.*
