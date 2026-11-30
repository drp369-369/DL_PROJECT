# EcoLens AI 2.0 — Baseline vs. Optimized Model Comparison (Stage C)

Evaluated once on the untouched held-out `test_manifest.csv` (`N = 713` images) after validation-based selection. Original Phase 3 baselines are preserved untouched.

---

## 1. Overall Test Set Comparison (`N = 713`)

| Metric | Custom CNN (Baseline) | MobileNetV2 1.0 (6-ep Baseline) | **MobileNetV2 2.0 (`exp_mobilenet_extended`)** | Delta (2.0 vs 1.0) |
|---|---:|---:|---:|---:|
| **Test Accuracy** | 40.81% | 61.85% | **71.67%** | **+9.82%** |
| **Macro Precision** | 0.4399 | 0.7188 | **0.7502** | **+0.0314** |
| **Macro Recall** | 0.4124 | 0.6147 | **0.7076** | **+0.0929** |
| **Macro F1-Score** | 0.3474 | 0.5826 | **0.6949** | **+0.1123** |
| **Weighted F1-Score** | 0.3334 | 0.6036 | **0.7076** | **+0.1040** |
| **Parameters** | 491,721 | 2,589,257 | 2,589,257 | 0 |
| **Keras Size (MB)** | 5.72 MB | 26.97 MB | 26.97 MB | 0 |

---

## 2. Per-Class Test Performance (`EcoLens 2.0` vs `1.0`)

| Class | Support | 1.0 F1 | **2.0 Precision** | **2.0 Recall** | **2.0 F1** | F1 Delta |
|---|---:|---:|---:|---:|---:|---:|
| Cardboard | 69 | 0.7227 | 0.8421 | 0.6957 | **0.7619** | +0.0392 |
| **Food Organics** | **61** | **0.0635** | **0.9130** | **0.3443** | **0.5000** | **+0.4365** |
| Glass | 63 | 0.5773 | 0.8966 | 0.4127 | 0.5652 | -0.0121 |
| Metal | 119 | 0.6699 | 0.7611 | 0.7227 | **0.7414** | +0.0715 |
| Miscellaneous Trash | 75 | 0.4465 | 0.5581 | 0.6400 | **0.5963** | +0.1498 |
| Paper | 75 | 0.7097 | 0.8571 | 0.8800 | **0.8684** | +0.1587 |
| Plastic | 138 | 0.7127 | 0.7143 | 0.7971 | **0.7534** | +0.0407 |
| Textile Trash | 47 | 0.6880 | 0.5432 | 0.9362 | 0.6875 | -0.0005 |
| Vegetation | 66 | 0.6535 | 0.6667 | 0.9394 | **0.7799** | +0.1264 |

**Key Observations:**
- **`Food Organics` Recall** jumped from `3.28%` (`2/61`) to **`34.43%` (`21/61`)**, lifting F1 from `0.0635` to `0.5000` (`+0.4365`). Remaining misclassifications for `Food Organics` are `24` as `Miscellaneous Trash`, `12` as `Vegetation`, `2` as `Plastic`, `1` as `Cardboard`, `1` as `Metal`.
- **Saved Artifact:** `results/experiments/exp_mobilenet_extended/confusion_matrix.png`
