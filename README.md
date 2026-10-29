# EcoLens AI: Explainable Smart Waste Classification & Intelligent Recycling Assistant

[![Python 3.10](https://img.shields.io/badge/python-3.10-blue.svg)](https://www.python.org/downloads/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.11--2.15-orange.svg)](https://tensorflow.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-red.svg)](https://streamlit.io)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Tests: Passing](https://img.shields.io/badge/Tests-18%20Passed-brightgreen.svg)](tests/)

> **Course:** CS3202 Deep Learning — Semester V  
> **Repository:** `EcoLens-AI`

---

## 📌 Project Overview

**EcoLens AI** is an explainable, edge-deployable deep learning solution designed to address urban solid waste sorting challenges. Utilizing the benchmark **RealWaste** dataset (UCI Machine Learning Repository), EcoLens AI classifies waste into 9 categories, produces visual explanations via **Grad-CAM** heatmaps to ensure algorithmic accountability, quantizes models with **TensorFlow Lite (TFLite)** for edge efficiency, and delivers actionable, real-time disposal advice through a **Streamlit** web application.

### Canonical RealWaste Classes (9 Categories)
1. **Cardboard** — Blue / Recyclable Bin
2. **Food Organics** — Green / Compost Bin
3. **Glass** — Glass / Recyclables Bin
4. **Metal** — Yellow / Metals Bin
5. **Miscellaneous Trash** — Black/Red / Landfill Bin
6. **Paper** — Blue / Paper Bin
7. **Plastic** — Yellow / Plastics Bin
8. **Textile Trash** — Specialized Drop-off / Donation
9. **Vegetation** — Green / Yard Waste Bin

---

## 🗂️ Project Structure

The repository is organized following an enterprise deep learning structure:

```
DL_PROJECT/
├── configs/
│   └── config.yaml              # Central configuration (hyperparameters, paths, labels)
├── data/
│   ├── raw/                     # Original RealWaste images (.gitignore)
│   ├── processed/               # Preprocessed image tensors (.gitignore)
│   └── manifests/               # Train, validation, and test split manifests
├── notebooks/                   # Jupyter notebooks for EDA and prototyping
├── src/
│   └── ecolens/                 # Core Python package
│       ├── __init__.py          # Package initialization
│       ├── data/                # Data loaders, augmentation, generators
│       ├── models/              # Custom CNN & MobileNetV2 transfer learning
│       ├── training/            # Training loops, loss functions, callbacks
│       ├── evaluation/          # Confusion matrix, macro F1, precision/recall
│       ├── explainability/      # Grad-CAM heatmap generation & overlays
│       ├── optimization/        # TFLite post-training quantization routines
│       ├── inference/           # Inference pipeline & Streamlit UI components
│       └── utils/               # Pathlib paths, logger, YAML configuration loader
├── artifacts/
│   └── models/                  # Saved weights (.keras) & TFLite models (.gitignore)
├── results/
│   ├── metrics/                 # Evaluation reports & metric summaries (.gitignore)
│   ├── figures/                 # Confusion matrices, loss graphs, Grad-CAM (.gitignore)
│   └── benchmarks/              # Latency & memory benchmark logs (.gitignore)
├── docs/
│   ├── architecture.md          # End-to-end system architecture
│   ├── contribution_guide.md    # Multi-contributor Git workflow & team roles
│   └── experiment_log.md        # Register of model experiments
├── tests/                       # Automated test suite (imports, paths, config)
├── presentation/                # Presentation slides, diagrams, and project assets
├── .env.example                 # Environment variables template
├── .gitignore                   # Safe exclusions for datasets, weights, caches
├── pyproject.toml               # Python package configuration
├── requirements.txt             # Dependency specification with Python 3.10 guidance
└── README.md                    # Project documentation
```

---

## 🚀 Quickstart & Setup Guide

### 1. Prerequisites
- **Python:** 3.10.x (Recommended: 3.10.11; Compatible: 3.10 – 3.11). TensorFlow wheels on Windows have optimal stability on 3.10.
- **Git:** Version control.

### 2. Environment Setup
Clone the repository and set up a clean Python virtual environment:

```bash
# Clone the repository
git clone https://github.com/<your-org-or-user>/EcoLens-AI.git
cd EcoLens-AI

# Create virtual environment (Python 3.10)
python -m venv .venv

# Activate virtual environment
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate

# Upgrade pip & install package in editable mode with dependencies
pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

### 3. Running the Test Suite
The repository includes automated tests to verify package imports, path resolution, and configuration schema:

```bash
# Using standard library unittest (no external packages required):
python -m unittest discover tests

# Using pytest:
pytest tests
```

---

## 👥 Team Roles & Collaborative Workflow

The project is developed cooperatively by three team members:

- **Member 1:** Repository structure, data pipeline conventions, and configuration.
- **Member 2:** Dependency management, experiment reproducibility, and model tuning.
- **Member 3:** Testing suite, documentation, and Streamlit application integration.

> **Team Workflow Rule:** Each contributor works on dedicated feature branches (`feature/<name>`) from their own genuine GitHub account. Pull requests require peer review before merging into `main`. Direct commits to `main` and fake/impersonated commits are strictly forbidden. See [Contribution Guide](docs/contribution_guide.md) for full instructions.

---

## 📈 Roadmap & Phase Deliverables

- [x] **Phase 0:** Repository Foundation, Modular Structure, Logging, Paths, & Tests *(Complete)*
- [x] **Phase 1:** Dataset Acquisition (RealWaste), EDA, Stratified Splitting & Manifests *(Complete)*
- [x] **Phase 2:** Baseline Custom CNN Architecture, Leak-Free tf.data Pipeline & Training Engine *(Complete)*
- [ ] **Phase 3:** Transfer Learning (MobileNetV2) & Explainable AI (Grad-CAM) Visual Heatmaps
- [ ] **Phase 4:** Edge Model Optimization (TFLite Post-Training Quantization)
- [ ] **Phase 5:** Interactive Streamlit Application & Intelligent Disposal Assistant
- [ ] **Phase 6:** Benchmarking, Documentation Finalization, & Presentation Delivery
