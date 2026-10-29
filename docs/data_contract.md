# EcoLens AI — Data Contract & Manifest Schema Specification

**Course:** CS3202 Deep Learning, Semester V  
**Project:** EcoLens AI — Smart Waste Classification

---

## 1. Specification Overview

This document specifies the interface contract between the Phase 1 data pipeline and downstream training, evaluation, explainability, and inference modules (Phases 2 through 5). Adherence to this contract guarantees that models receive strictly validated, leak-free, and uniformly formatted image tensors.

---

## 2. Canonical Label Mapping (0–8 Invariant)

The system enforces a strict 0-indexed categorical mapping across all manifest files, loss functions, one-hot encodings, evaluation metrics, and UI display components:

| Index (`label_idx`) | String Label (`class_label`) | Primary Waste Material | Canonical Bin |
| :---: | :--- | :--- | :--- |
| `0` | **Cardboard** | Corrugated cardboard, cereal boxes, cartons | Blue (Paper/Cardboard) |
| `1` | **Food Organics** | Food scraps, peels, organic remains | Green (Compost/Organics) |
| `2` | **Glass** | Clear & colored bottles, broken jars | Glass Recycling |
| `3` | **Metal** | Aluminum soda cans, tin food cans, metal caps | Yellow (Dry Recyclables) |
| `4` | **Miscellaneous Trash** | Polystyrene foam, mixed composites, non-recyclables | Black/Red (Landfill) |
| `5` | **Paper** | Office paper, newsprint, envelopes, magazines | Blue (Paper) |
| `6` | **Plastic** | Rigid beverage bottles, milk jugs, detergent containers | Yellow (Plastics) |
| `7` | **Textile Trash** | Fabric scraps, damaged garments, towels | Specialized Drop-off |
| `8` | **Vegetation** | Yard leaves, plant cuttings, branches | Green (Yard Waste) |

---

## 3. Split Manifest Schema (`train_manifest.csv`, `val_manifest.csv`, `test_manifest.csv`)

Every split manifest is saved in `data/manifests/` as a standardized CSV file conforming to the following column schema:

| Column Name | Data Type | Nullable | Description / Constraints |
| :--- | :--- | :---: | :--- |
| `filepath` | `string` | No | Relative path from repository root (using forward slashes `/`). Example: `data/raw/realwaste/RealWaste/Plastic/Plastic_102.jpg`. |
| `filename` | `string` | No | Base file name including extension. Example: `Plastic_102.jpg`. |
| `class_label` | `string` | No | Categorical class name matching one of the 9 canonical labels. |
| `label_idx` | `integer` | No | Integer from 0 to 8 corresponding strictly to `class_label`. |
| `width` | `integer` | No | Native image width in pixels (e.g. 524). |
| `height` | `integer` | No | Native image height in pixels (e.g. 524). |
| `channels` | `integer` | No | Number of color channels (expected 3 for RGB). |
| `sha256` | `string` | No | 64-character SHA-256 cryptographic hash of raw file bytes. |
| `group_id` | `string` | No | Cluster identifier (e.g. `grp_00012`) assigned to duplicate or near-duplicate items. Guaranteed disjoint across splits. |
| `split` | `string` | No | Designated partition: `"train"`, `"val"`, or `"test"`. |

---

## 4. Input Image Contracts for Downstream Models

Downstream training pipelines (Custom CNN and MobileNetV2) consume image tensors under the following invariant constraints:

- **Format:** RGB color space (3 channels). Grayscale or single-channel images must be converted via `image.convert("RGB")`.
- **Target Resolution:** Scaled to **224×224 pixels** using bilinear or bicubic interpolation.
- **Normalization:**
  - **Custom CNN:** Scaled to $[0.0, 1.0]$ via pixel division by 255.0.
  - **MobileNetV2:** Normalized using `tf.keras.applications.mobilenet_v2.preprocess_input` (scaling to $[-1.0, 1.0]$).
- **Batching:** Default batch size of **32** images per tensor.
- **Data Augmentation:** Permitted **only on the training split**. Validation and test sets must remain deterministic and unaltered.

---

## 5. Downstream Manifest Consumption Pattern

Training scripts load dataset splits directly from CSV manifests using standard pandas or TensorFlow Dataset APIs:

```python
import pandas as pd
import tensorflow as tf
from pathlib import Path
from ecolens.utils.paths import PROJECT_ROOT, DATA_MANIFESTS_DIR

def load_split_dataframe(split_name: str) -> pd.DataFrame:
    manifest_path = DATA_MANIFESTS_DIR / f"{split_name}_manifest.csv"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest missing: {manifest_path}")
    df = pd.read_csv(manifest_path)
    # Ensure absolute path resolution
    df["full_path"] = df["filepath"].apply(lambda p: str((PROJECT_ROOT / p).resolve()))
    return df

# Example consumption:
# train_df = load_split_dataframe("train")
# val_df = load_split_dataframe("val")
# test_df = load_split_dataframe("test")
```
