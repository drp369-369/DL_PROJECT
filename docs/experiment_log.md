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
| `EXP-001` | *Pending Run* | Member 1/2 | Custom CNN (RealWaste 30 Ep) | 42 | 30 | 32 | 5e-4 | — | — | — | — | `artifacts/models/custom_cnn_best.keras` | Full training on RealWaste dataset via Colab/GPU. |
| `EXP-002` | *Pending* | Member 2 | MobileNetV2 (Phase 1 Frozen) | 42 | 15 | 32 | 1e-3 | — | — | — | — | `artifacts/models/mobilenetv2_p1.keras` | Feature extraction backbone. |
| `EXP-003` | *Pending* | Member 2 | MobileNetV2 (Phase 2 Fine-tuned) | 42 | 15 | 32 | 5e-5 | — | — | — | — | `artifacts/models/mobilenetv2_best.keras` | Unfreeze from layer 100. |
| `EXP-004` | *Pending* | Member 1/3 | TFLite Dynamic Range INT8 | 42 | — | 1 | — | — | — | — | — | `artifacts/models/mobilenetv2_dynamic_range.tflite` | Edge optimization benchmark. |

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
