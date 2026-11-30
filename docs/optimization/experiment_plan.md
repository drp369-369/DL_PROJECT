# EcoLens AI 2.0 — Minimal Controlled Experiment Plan

**Objective:** Systematically optimize MobileNetV2 classification performance (especially `Food Organics` recall) and generalization using strictly `train_manifest.csv` (3,327 samples) and `val_manifest.csv` (712 samples). `test_manifest.csv` (713 samples) remains untouched until final model selection.

**Isolation Rule:** Original checkpoints (`artifacts/models/*`) and Phase 3 results (`results/metrics/*`) are preserved untouched. All new experiments save to `artifacts/experiments/<exp_id>/` and `results/experiments/<exp_id>/`.

---

## Track 1: Fast Controlled Ablations (Cached MobileNetV2 Bottleneck Features)
To isolate single-variable effects without 10+ hours of CPU overhead, `1280`-dim GlobalAveragePooling features are extracted once from the frozen ImageNet MobileNetV2 backbone (`seed=42`, batch size `32`, `20` epochs, `Dense(256) + BN + Dropout + Dense(9)`):

1. **Optimizers (7 controlled runs, fixed LR where applicable):**
   - `SGD`, `SGD+Momentum (0.9)`, `Nesterov Momentum (0.9)`, `AdaGrad`, `AdaDelta`, `RMSprop`, `Adam`
2. **Learning-Rate Schedules (5 controlled runs with best optimizer):**
   - `Fixed LR`, `Step Decay`, `Exponential Decay`, `ReduceLROnPlateau`, `Cosine Decay`
3. **Regularization (5 controlled runs):**
   - `None (baseline head)`, `L1 (1e-4)`, `L2 (1e-4)`, `Dropout (0.4)`, `EarlyStopping (patience=4)`

## Track 2: End-to-End MobileNetV2 & Food Organics Interventions
Using the best optimizer/schedule/regularization from Track 1, train full two-stage MobileNetV2 (`Stage A` frozen head warmup + `Stage B` fine-tuning from layer 100 with `BatchNormalization` kept in inference mode) plus data augmentation:

1. **`exp_mobilenet_extended`:** Extended two-stage schedule (`8` Stage 1 + `8` Stage 2 epochs with `ReduceLROnPlateau` + `EarlyStopping`) to fix the 6-epoch undertraining found in Stage A.
2. **`exp_mobilenet_class_weighted`:** Same schedule + inverse-frequency `class_weight` computed strictly from `train_manifest.csv` + targeted organic augmentation (`RandomBrightness`, `RandomContrast`, `RandomFlip`, `RandomRotation`).
3. **`exp_mobilenet_focal`:** Same schedule + Sparse Categorical Focal Loss ($\gamma = 2.0$) with train-only $\alpha$ weights to focus gradients on hard/confused examples (`Food Organics` vs `Vegetation` / `Miscellaneous Trash`).

## Selection Criterion
Candidate selection is performed **strictly on `val_manifest.csv`** using a composite of **Validation Macro F1** and **Validation `Food Organics` Recall** without inspecting `test_manifest.csv`.
