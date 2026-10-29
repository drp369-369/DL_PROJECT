# EcoLens AI — Dataset Card: RealWaste

**Course:** CS3202 Deep Learning, Semester V  
**Canonical Dataset Reference:** RealWaste (UCI Machine Learning Repository #908)  
**Permanent DOI:** [10.24432/C5SS4G](https://doi.org/10.24432/C5SS4G)  
**Authors:** Sam Single, Saeid Iranmanesh, Raad Raad (University of Wollongong)  
**Associated Publication:** *RealWaste: A Novel Real-Life Data Set for Landfill Waste Classification Using Deep Learning*, Information 2023, 14(12), 633. [DOI: 10.3390/info14120633](https://doi.org/10.3390/info14120633)

---

## 1. Dataset Provenance & Environmental Context

Unlike standard synthetic benchmark datasets (e.g., pristine objects photographed against uniform white backdrops like TrashNet), **RealWaste** was assembled directly within an operating municipal waste handling facility: the **Whyte's Gully Waste and Resource Recovery Facility** located in Wollongong, New South Wales, Australia.

- **Collection Point:** Point of reception and sorting conveyor lines under natural outdoor and industrial shed illumination.
- **Physical Condition:** Waste items reflect real-world landfill conditions—crushed cans, stained cardboard, torn plastic wrappers, soiled textiles, grease, and moisture.
- **Native Resolution:** Captured at high resolution and released at 524×524 pixels (RGB, 3 channels, JPEG format).

---

## 2. Licensing Audit & Discrepancy Record

An inspection of the official distribution endpoints reveals a formal **license discrepancy** between hosting entities:

| Distribution Channel | Entity / Repository | Declared License Terms |
| :--- | :--- | :--- |
| **UCI ML Repository** | [archive.ics.uci.edu/dataset/908/realwaste](https://archive.ics.uci.edu/dataset/908/realwaste) | **Creative Commons Attribution 4.0 International (CC BY 4.0)** |
| **Author Repository** | [github.com/sam-single/realwaste](https://github.com/sam-single/realwaste) | **Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0)** |

### Compliance & Governance Policy
- **Academic Context:** This project operates strictly as non-commercial educational coursework (CS3202 Deep Learning). The educational usage complies with the non-commercial stipulation of CC BY-NC-SA 4.0 and the attribution requirements of CC BY 4.0.
- **No Redistribution:** In compliance with ethical data governance, the EcoLens AI repository **does not redistribute, mirror, or re-host the raw image files**. All dataset assets are downloaded directly from the official sources to local environments and kept strictly out of version control via `.gitignore`.
- **Integrity Notice:** The license discrepancy is recorded objectively as observed. No claim of legal reconciliation between UCI and the authors is made without documented formal authorization.

---

## 3. Class Taxonomy & Domain Semantics

The dataset is partitioned into 9 mutually exclusive material categories. The canonical 0–8 indexing must remain invariant across all data loaders, model outputs, Grad-CAM visualizers, and user interfaces:

| Class Index | Label Name | Primary Material / Description | Typical Municipal Bin |
| :---: | :--- | :--- | :--- |
| `0` | **Cardboard** | Corrugated boxes, packaging cartons, paperboard | Blue (Paper/Cardboard) |
| `1` | **Food Organics** | Fruit/vegetable peels, leftover food scraps, organics | Green (Organics/Compost) |
| `2` | **Glass** | Beverage bottles, food jars, broken glassware | Glass Recyclables |
| `3` | **Metal** | Aluminum soda cans, tin food cans, foil containers | Yellow (Dry Recyclables) |
| `4` | **Miscellaneous Trash** | Polystyrene foam, composite packaging, non-recyclables | Black/Red (Landfill) |
| `5` | **Paper** | Newspapers, office sheets, brochures, receipts | Blue (Paper) |
| `6` | **Plastic** | PET beverage bottles, HDPE containers, plastic tubs | Yellow (Plastics) |
| `7` | **Textile Trash** | Clothing scraps, towels, fabric fragments | Specialized / Donation |
| `8` | **Vegetation** | Garden trimmings, leaves, branches, weeds | Green (Yard Waste) |

---

## 4. Known Biases, Sensor Limitations & Edge Cases

1. **Class Imbalance:**
   - Dominant classes: **Plastic** (~921 images) and **Metal** (~790 images).
   - Minority classes: **Textile Trash** (~318 images) and **Food Organics** (~411 images).
   - Requires macro-averaged metrics (Macro Precision, Macro Recall, Macro F1) and class weighting during model training to avoid majority bias.
2. **Visual Ambiguity & Soiled Surfaces:**
   - Food-stained paper or greasy cardboard frequently shares visual features with organic compost or landfill waste.
   - Transparent vs. opaque plastics: Clear plastic bottles frequently reveal backgrounds, requiring robust convolutional attention (audited via Grad-CAM).
3. **Background Correlation:**
   - Waste items rest upon concrete, gravel, metal conveyers, or rubber reception mats. The model must focus on the salient item rather than floor texture artifacts.

---

## 5. Dataset Acquisition & Google Colab Workflow

### Automated CLI Ingestion
```bash
python -m ecolens.data.acquisition
```

### Google Colab / Notebook Ingestion
```python
import os
import urllib.request
import zipfile

DATA_URL = "https://archive.ics.uci.edu/static/public/908/realwaste.zip"
FALLBACK_URL = "https://codeload.github.com/sam-single/realwaste/zip/refs/heads/main"
RAW_DIR = "data/raw"

os.makedirs(RAW_DIR, exist_ok=True)
zip_path = os.path.join(RAW_DIR, "realwaste.zip")

print("Downloading RealWaste dataset...")
try:
    urllib.request.urlretrieve(DATA_URL, zip_path)
except Exception as e:
    print(f"UCI download failed ({e}), attempting GitHub mirror...")
    urllib.request.urlretrieve(FALLBACK_URL, zip_path)

print("Extracting archive...")
with zipfile.ZipFile(zip_path, "r") as zf:
    zf.extractall(RAW_DIR)
print("Dataset extraction completed successfully.")
```

### Manual Download Fallback Instructions
If automated network requests are restricted by institutional proxy or firewall:
1. Navigate to: `https://archive.ics.uci.edu/dataset/908/realwaste`
2. Click **Download** (656.6 MB ZIP archive).
3. Extract the contents so that the 9 class directories sit inside `data/raw/realwaste/RealWaste/` or directly under `data/raw/realwaste/`.
4. Run `python -m ecolens.data.inventory` to verify file integrity.
