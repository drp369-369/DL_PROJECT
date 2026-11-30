# EcoLens AI 2.0 — Confidence Calibration & Uncertainty Report (Stage D)

**Model Evaluated:** `exp_mobilenet_extended`  
**Calibration Fit Split:** `val_manifest.csv` (`N = 712` samples) — never fit on `test_manifest.csv`.  
**Artifact:** `results/experiments/exp_mobilenet_extended/reliability_diagram.png`

---

## 1. Temperature Scaling Results

Fitting scalar $T > 0$ on validation logits by minimizing Negative Log-Likelihood (NLL) yielded **$T^* = 1.0000$**:

| Split | Condition | Accuracy | NLL | Brier Score | ECE |
|---|---|---:|---:|---:|---:|
| Validation (`N=712`) | Uncalibrated ($T=1.00$) | 0.7430 | 0.8099 | 0.3780 | 0.0617 |
| Validation (`N=712`) | Calibrated ($T^*=1.00$) | 0.7430 | 0.8099 | 0.3780 | 0.0617 |
| Test (`N=713`) | Uncalibrated ($T=1.00$) | 0.7167 | 0.8626 | 0.4036 | 0.0883 |
| Test (`N=713`) | Calibrated ($T^*=1.00$) | 0.7167 | 0.8626 | 0.4036 | 0.0883 |

**Interpretation:** Because `exp_mobilenet_extended` incorporates `L2=1e-4` weight decay, `Dropout(0.3)`, and `EarlyStopping` + `ReduceLROnPlateau`, its raw logits are already reasonably well-calibrated (`ECE = 0.0617` on validation, `0.0883` on test), so Temperature Scaling converges to $T^* = 1.0000$. Nevertheless, a high softmax score (`>= 0.80`) **never guarantees correctness** (~10.6% of validation predictions with confidence `>= 0.80` are still incorrect).

---

## 2. Empirical Confidence Threshold Selection (`val_manifest.csv`)

| Threshold | Accepted Count | Warned Count | Warning Rate | Accuracy (Confident) | Accuracy (Warned) |
|---:|---:|---:|---:|---:|---:|
| `0.40` | 687 | 25 | 3.51% | 75.69% | 36.00% |
| `0.50` | 647 | 65 | 9.13% | 77.59% | 41.54% |
| **`0.60`** | **575** | **137** | **19.24%** | **80.87%** | **46.72%** |
| `0.70` | 499 | 213 | 29.92% | 84.17% | 51.17% |
| `0.80` | 426 | 286 | 40.17% | 89.44% | 51.75% |

**Rationale:** Selecting **`0.60`** as the default Streamlit low-confidence warning threshold pushes accuracy on accepted predictions above **80%** (`80.87%`) while flagging `19.24%` of ambiguous inputs for manual inspection.
