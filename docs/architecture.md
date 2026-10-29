# EcoLens AI — System Architecture

**Course:** CS3202 Deep Learning, Semester V  
**Project:** EcoLens AI — Explainable Smart Waste Classification and Intelligent Recycling Assistant

---

## 1. System Overview

EcoLens AI is an end-to-end deep learning framework designed to automate solid waste classification, explain model predictions visually using Gradient-weighted Class Activation Mapping (Grad-CAM), optimize models for low-latency edge deployment using TensorFlow Lite (TFLite), and present actionable recycling guidance via an interactive Streamlit application.

```mermaid
flowchart TD
    A[RealWaste Dataset<br/>UCI Repository 9 Classes] --> B[Data Pipeline & Manifests<br/>Stratified 70/15/15 Split]
    B --> C1[Custom CNN Baseline]
    B --> C2[MobileNetV2 Transfer Learning]
    C1 --> D1[Evaluation & Metrics<br/>F1, Precision, Confusion Matrix]
    C2 --> D2[Evaluation & Metrics<br/>F1, Precision, Confusion Matrix]
    C1 --> E1[Grad-CAM Explainability<br/>conv2d_last]
    C2 --> E2[Grad-CAM Explainability<br/>Conv_1]
    C2 --> F[TFLite Edge Optimization<br/>FP32 & INT8 Dynamic Quantization]
    E2 --> G[Interactive Streamlit App]
    F --> G
    G --> H[Recycling Guidance & Bin Allocation]
```

---

## 2. Modular Architecture & Directory Mapping

The codebase follows a strictly modular layout separating configuration, data ingestion, core modeling, explainability, optimization, evaluation, and presentation:

```
DL_PROJECT/
├── configs/
│   └── config.yaml              # Central experiment & pipeline configuration
├── data/
│   ├── raw/                     # Original, immutable RealWaste images (.gitignore)
│   ├── processed/               # Preprocessed & resized tensors (.gitignore)
│   └── manifests/               # Stratified split index manifests (train/val/test)
├── notebooks/                   # Prototyping & EDA notebooks
├── src/
│   ├── __init__.py
│   └── ecolens/                 # Core Python package
│       ├── __init__.py          # Package exports & versioning
│       ├── data/                # Ingestion, augmentation, dataset generators
│       ├── models/              # Custom CNN & MobileNetV2 model builders
│       ├── training/            # Training loops, callbacks, learning rate schedules
│       ├── evaluation/          # Metrics calculation, confusion matrix, benchmarking
│       ├── explainability/      # Grad-CAM heatmap generation & visual overlays
│       ├── optimization/        # TFLite conversion & quantization routines
│       ├── inference/           # Prediction engines & Streamlit interface
│       └── utils/               # Pathlib paths, logging, configuration helpers
├── artifacts/
│   └── models/                  # Trained weights (.keras) & TFLite models (.gitignore)
├── results/
│   ├── metrics/                 # Classification reports, JSON metrics (.gitignore)
│   ├── figures/                 # Confusion matrices, loss curves, Grad-CAM plots (.gitignore)
│   └── benchmarks/              # Latency & throughput benchmarks (.gitignore)
├── docs/
│   ├── architecture.md          # Architectural specifications (this document)
│   ├── contribution_guide.md    # Multi-contributor Git workflow & team roles
│   └── experiment_log.md        # Reproducible experiment tracking register
├── tests/                       # Unit & integration test suite
├── presentation/                # Slides, posters, and demonstration materials
├── requirements.txt             # Project dependencies with Python 3.10 constraints
├── pyproject.toml               # Package setup for editable install (`pip install -e .`)
├── .gitignore                   # Exclusions for data, weights, envs, and credentials
└── README.md                    # Project landing page & quickstart
```

---

## 3. Data Specification: RealWaste Dataset

The system targets the **RealWaste** benchmark from the UCI Machine Learning Repository.

### Canonical Class Indices (Strict 0–8 Indexing)
All dataset manifests, model classification heads, Grad-CAM visualizers, and Streamlit prediction maps strictly maintain the canonical order:
1. `0: Cardboard`
2. `1: Food Organics`
3. `2: Glass`
4. `3: Metal`
5. `4: Miscellaneous Trash`
6. `5: Paper`
7. `6: Plastic`
8. `7: Textile Trash`
9. `8: Vegetation`

### Stratified Splitting Policy
- **Train Split (70%)**: Used for model weight optimization.
- **Validation Split (15%)**: Used for early stopping, model checkpointing, and hyperparameter tuning.
- **Test Split (15%)**: Strict hold-out evaluation set never exposed to training or threshold calibration.
- **Deterministic Seed**: Global seed `42` ensures bit-for-bit split reproducibility across contributors.

---

## 4. Modeling & Training Pipelines

### 4.1 Custom CNN Baseline (Trained from Scratch)

The custom baseline is implemented in [src/ecolens/models/custom_cnn.py](file:///c:/DL_PROJECT/src/ecolens/models/custom_cnn.py) and trained strictly without pretrained weights.

- **Input Tensor Contract:** Shape `(B, 224, 224, 3)`, float32, normalized to range `[0.0, 1.0]`.
- **Convolutional Backbone:**
  - **Block 1:** Conv2D (32 filters, 3×3, same) $\rightarrow$ BatchNormalization $\rightarrow$ ReLU $\rightarrow$ MaxPooling2D (2×2).
  - **Block 2:** Conv2D (64 filters, 3×3, same) $\rightarrow$ BatchNormalization $\rightarrow$ ReLU $\rightarrow$ MaxPooling2D (2×2).
  - **Block 3:** Conv2D (128 filters, 3×3, same) $\rightarrow$ BatchNormalization $\rightarrow$ ReLU $\rightarrow$ MaxPooling2D (2×2).
  - **Block 4 (`conv2d_last`):** Conv2D (256 filters, 3×3, same) $\rightarrow$ BatchNormalization $\rightarrow$ ReLU $\rightarrow$ MaxPooling2D (2×2).
- **Architectural Rationales:**
  - **Batch Normalization:** Stabilizes inter-layer distributions, accelerates gradient propagation, reduces internal covariate shift, and provides mild regularization across the ~4.7k image dataset.
  - **Global Average Pooling (GAP):** Aggregates each 2D feature map of `conv2d_last` into a single scalar value. Unlike a dense flattening layer (which would introduce millions of parameters), GAP eliminates spatial parameter explosion (keeping total parameters at ~1.2M), mitigates overfitting, and natively preserves spatial localization essential for downstream Grad-CAM attribution.
  - **Dropout (0.4):** Inserted between fully-connected dense layers to prevent neuron co-adaptation and improve validation generalization.
  - **Classification Head:** Dense(256) $\rightarrow$ BN $\rightarrow$ ReLU $\rightarrow$ Dropout(0.4) $\rightarrow$ Dense(128) $\rightarrow$ BN $\rightarrow$ ReLU $\rightarrow$ Dense(9, activation="softmax").
- **Loss & Optimizer:**
  - **Loss:** `SparseCategoricalCrossentropy(from_logits=False)` matched directly to integer-encoded labels (`label_idx` $\in [0, 8]$).
  - **Optimizer:** Adam with initial learning rate $\eta = 5 \times 10^{-4}$ and L2 weight decay ($10^{-4}$).
- **Training Callbacks & Safety:**
  - `ModelCheckpoint`: Preserves best model weights to `artifacts/models/custom_cnn_best.keras` based on validation loss.
  - `EarlyStopping`: Halts training when validation loss fails to improve for 7 consecutive epochs, restoring the best weights.
  - `ReduceLROnPlateau`: Halves learning rate when validation loss plateaus for 3 epochs (min $\text{lr} = 10^{-6}$).
  - `CSVLogger`: Logs per-epoch train and validation metrics to `results/metrics/custom_cnn_history.csv`.

### 4.2 MobileNetV2 Transfer Learning
- Pre-trained ImageNet backbone with inverted residual blocks.
- **Phase 1 (Feature Extraction)**: Backbone frozen (`trainable = False`), training custom dense projection head (`epochs = 15`, `lr = 1e-3`).
- **Phase 2 (Fine-Tuning)**: Unfreeze backbone from layer 100 onwards with reduced learning rate (`epochs = 15`, `lr = 5e-5`).
- Target last convolutional layer for Grad-CAM: `Conv_1`.

---

## 5. Explainability (XAI) & Optimization

### 5.1 Grad-CAM Visual Inspection
- Computes gradients of the top predicted class score with respect to feature activation maps of the final convolutional layer.
- Produces normalized 2D heatmaps overlaid onto the original 224x224 RGB input image.
- Verifies that model decisions rely on true item features (e.g. bottle mouth, cardboard texture) rather than background artifacts.

### 5.2 Edge Model Quantization
- Exports best MobileNetV2 model to TensorFlow Lite (`.tflite`).
- Implements Post-Training Quantization (Dynamic Range / INT8) to minimize storage footprint and achieve sub-50ms inference latency for edge deployment.

---

## 6. Runtime Environment & Portability

- **Python Version**: 3.10.x (Recommended: 3.10.11; Compatible: 3.10 – 3.11).
- **Paths**: All file references use `pathlib.Path` relative to `PROJECT_ROOT`. Hardcoded absolute paths or personal machine directories are strictly forbidden.
- **Logging**: Configured via `ecolens.utils.logger` to provide uniform console and file logs.
