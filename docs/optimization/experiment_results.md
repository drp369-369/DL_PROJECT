# EcoLens AI 2.0 — Controlled Experiment Results (Stage B)

All Track 1 and Track 2 experiments were conducted strictly on `train_manifest.csv` (`3,327` samples) and `val_manifest.csv` (`712` samples) with `seed=42`. `test_manifest.csv` was never used during training or hyperparameter selection.

---

## 1. Track 1: Fast Controlled Ablations (Cached MobileNetV2 1280-dim GAP Features)

### 1.1 Optimizers (`20` epochs, `batch_size=32`, `L2=1e-4`, `Dropout=0.3`)
| Optimizer | Val Accuracy | Val Macro F1 | Food Organics Recall | Time (s) |
|---|---:|---:|---:|---:|
| SGD (`lr=1e-2`) | 0.7851 | 0.7844 | 0.8710 | 12.94 |
| SGD + Momentum (`0.9`) | 0.8020 | 0.8019 | **0.9194** | 12.56 |
| Nesterov Momentum (`0.9`) | 0.7978 | 0.7975 | 0.8871 | 13.45 |
| AdaGrad (`lr=1e-2`) | 0.7949 | 0.7967 | 0.9032 | 13.00 |
| AdaDelta (`lr=1.0`) | **0.8174** | **0.8170** | 0.8387 | 15.43 |
| RMSprop (`lr=1e-3`) | 0.7893 | 0.7885 | 0.8548 | 14.73 |
| Adam (`lr=1e-3`) | 0.8160 | 0.8164 | 0.8710 | 14.39 |

*Gradient Descent Variants:* Full-batch GD computes exact gradients over all 3,327 samples per step (high memory/slow); Stochastic GD updates per single sample (noisy); Mini-batch GD (`batch_size=32`) balances vectorized throughput with stochastic regularization.

### 1.2 Learning-Rate Schedules (`Adam`, `lr_0=1e-3`, `20` epochs)
| Schedule | Val Accuracy | Val Macro F1 | Food Organics Recall | Time (s) |
|---|---:|---:|---:|---:|
| Fixed LR (`1e-3`) | 0.8160 | 0.8164 | 0.8710 | 14.08 |
| Step Decay (`0.5x / 5 ep`) | 0.8188 | 0.8201 | 0.9032 | 13.91 |
| **Exponential Decay** (`exp(-0.1*ep)`) | **0.8315** | **0.8321** | **0.9194** | 14.54 |
| ReduceLROnPlateau (`factor=0.5, p=2`) | 0.8230 | 0.8262 | 0.9032 | 14.17 |
| Cosine Decay (`alpha=0.05`) | 0.8244 | 0.8271 | 0.9032 | 13.89 |

### 1.3 Regularization (`Adam`, `lr=1e-3`, `20` epochs)
| Regularization | Val Accuracy | Val Macro F1 | Food Organics Recall | Epochs Run |
|---|---:|---:|---:|---:|
| No Regularization | 0.7219 | 0.7168 | 0.6935 | 20 |
| L1 (`1e-4`) | 0.7654 | 0.7627 | 0.8548 | 20 |
| **L2 (`1e-4`)** | **0.8216** | **0.8182** | 0.9194 | 20 |
| Dropout (`0.4`) | 0.8048 | 0.8037 | **0.9355** | 20 |
| L2 (`1e-4`) + Dropout (`0.3`) + EarlyStop | 0.7907 | 0.7953 | **0.9355** | 9 |

---

## 2. Track 2: End-to-End Two-Stage MobileNetV2 & Food Organics Investigation

### Root Cause of Baseline `Food Organics` Deficit
In the Phase 3 baseline (`mobilenetv2_best.keras`), `Food Organics` had `1.0000` precision but `0.0328` recall (`2/61` test items). Audit findings showed:
1. **Severe undertraining:** The saved baseline ran only `4 + 2 = 6` epochs while `val_loss` was still falling (`1.1893`).
2. **Visual & textural overlap:** Unripe/leafy food scraps overlap with `Vegetation` (`25/61` misclassified) and packaged/mixed scraps overlap with `Miscellaneous Trash` (`33/61` misclassified).

### End-to-End Validation Comparison (`val_manifest.csv`, `N=712`)
| Experiment | Val Accuracy | Val Macro F1 | Food Organics Precision | Food Organics Recall | Food Organics F1 | Train Time |
|---|---:|---:|---:|---:|---:|---:|
| Original Baseline (6 epochs) | 0.6166 | — | — | — | — | 353.8s |
| **`exp_mobilenet_extended`** (`8+8` ep, ReduceLR) | **0.7430** | 0.7373 | **0.9459** | **0.5645** | **0.7071** | 923.6s |
| `exp_mobilenet_class_weighted` (train-only weights) | 0.7374 | **0.7399** | — | 0.5000 | — | 978.5s |

**Selection Decision:** `exp_mobilenet_extended` achieved higher validation accuracy (`74.30%`) and higher `Food Organics` recall (`56.45%` vs `50.00%`), because RealWaste's `Food Organics` (`288` train samples) is not severely outnumbered, so resolving the 6-epoch undertraining alone drove the primary recovery without perturbing class balance.
