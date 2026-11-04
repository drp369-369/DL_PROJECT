# EcoLens AI — Technical Architecture & System Design

**Course:** CS3202 Deep Learning, Semester V  
**Project:** EcoLens AI — Explainable Smart Waste Classification and Intelligent Recycling Assistant  
**Release:** Phase 4 Final Submission

---

## 1. System Overview & Architecture Diagram

EcoLens AI is architected as a layered, modular full-stack machine learning system comprising four primary subsystems:
1. **Data Ingestion & Integrity Engine:** Manages dataset splitting, deduplication, and preprocessing contracts.
2. **Deep Learning & Inference Subsystem:** Houses trained Keras models, optimized TFLite interpreters, and inference wrappers.
3. **Interpretability & Optimization Engine:** Implements Grad-CAM feature attribution and post-training quantization.
4. **Presentation & Guidance Layer:** Powers the interactive Streamlit user interface and the rule-based Intelligent Recycling Assistant.

```mermaid
flowchart TD
    subgraph UI ["Presentation & User Interface (Streamlit)"]
        A["app.py / Multi-Page Router"]
        P1["Home & Overview"]
        P2["Waste Classification"]
        P3["Model Comparison"]
        P4["Transparency & Model Card"]
        A --> P1
        A --> P2
        A --> P3
        A --> P4
    end

    subgraph INGEST ["Input Ingestion & Validation"]
        UP["Uploaded Image / Test Sample"] --> VAL["Image Validator (Format, Size, Dim)"]
        VAL --> PREP["Preprocessing Router"]
    end

    subgraph ENGINE ["Inference Subsystem (WastePredictor)"]
        PREP --> |"MobileNetV2 [-1.0, 1.0]"| M_KERAS["MobileNetV2 Keras Checkpoint"]
        PREP --> |"Custom CNN [0.0, 1.0]"| M_CNN["Custom CNN Keras Checkpoint"]
        PREP --> |"TFLite Quantized"| M_TFLITE["TFLite Interpreter (FP32 / FP16 / INT8)"]
        
        M_KERAS --> LOGITS["Softmax Probability Generator"]
        M_CNN --> LOGITS
        M_TFLITE --> LOGITS
        
        LOGITS --> TOPK["Top-K Ranking & Confidence Scorer"]
    end

    subgraph EXPLAIN ["Explainability (Grad-CAM)"]
        M_KERAS --> |"tf.GradientTape"| GC["GradCAMExplainer"]
        GC --> |"d y_c / d A_k"| POOL["Global Average Pooling of Gradients"]
        POOL --> HEATMAP["ReLU & Normalized Heatmap (224x224)"]
        HEATMAP --> OVERLAY["Colormap Superimposition (Jet/Viridis)"]
    end

    subgraph ASSIST ["Intelligent Recycling Assistant"]
        TOPK --> REC["Knowledge Base Rules Engine"]
        REC --> GUIDANCE["Bin Assignment, Checklist, Contamination, Disclaimer"]
    end

    P2 --> INGEST
    TOPK --> P2
    OVERLAY --> P2
    GUIDANCE --> P2
```

---

## 2. Component Layout & Responsibilities

| Module | Source File | Responsibilities |
|---|---|---|
| **Streamlit Entrypoint** | `app.py` | Configures browser metadata, injects responsive CSS styling, renders the sidebar navigation, and routes requests to active pages. |
| **Page Layouts** | `src/ecolens/app/pages.py` | Implements the four standalone view functions (`render_home_page`, `render_classification_page`, `render_comparison_page`, `render_transparency_page`). Coordinates cached loaders and visual components. |
| **Reusable UI Components** | `src/ecolens/app/components.py` | Provides file upload validators, image resolution checks, custom CSS styling, limitation callouts, and academic footers. |
| **Visualization Helpers** | `src/ecolens/app/visualization.py` | Encapsulates Matplotlib and Seaborn plotting routines for horizontal top-$k$ bar charts, 9-class distributions, 3-panel Grad-CAM figures, and confusion matrices. |
| **Recycling Assistant** | `src/ecolens/app/recommendations.py` | Pure Python knowledge base mapping canonical RealWaste classes to disposal bins, contamination warnings, preparation steps, and municipal disclaimers. |
| **Inference Engine** | `src/ecolens/inference/predict.py` | Unified class `WastePredictor` supporting Keras `.keras` checkpoints and TFLite `.tflite` interpreters. Handles preprocessing contracts, probability calibration, and top-$k$ sorting. |
| **Explainability Engine** | `src/ecolens/explainability/gradcam.py` | Reusable `GradCAMExplainer` supporting both flat sequential models and nested backbone architectures via gradient-weighted feature activation mapping. |
| **Optimization Subsystem** | `src/ecolens/optimization/quantize.py` | TFLite export converters for float32 baseline, dynamic-range INT8, and half-precision float16 post-training quantization. |

---

## 3. End-to-End Dataflow & Ingestion Pipeline

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant UI as Streamlit UI
    participant Val as Image Validator
    participant Pred as WastePredictor
    participant DL as Keras / TFLite Model
    participant GC as GradCAMExplainer
    participant Rec as Recycling Assistant

    User->>UI: Uploads Waste Photo (e.g. Cardboard_102.jpg)
    UI->>Val: validate_uploaded_image(file)
    Val-->>UI: is_valid=True, PIL.Image (RGB)
    
    UI->>Pred: predict(pil_image, top_k=3)
    Pred->>Pred: preprocess_image() -> [-1.0, 1.0] Tensor (1, 224, 224, 3)
    Pred->>DL: Forward pass / invoke()
    DL-->>Pred: Raw Logits / Probabilities
    Pred->>Pred: Softmax calibration & Top-K sorting
    Pred-->>UI: Top-K, Confidence (74.3%), Class ("Cardboard")

    UI->>Rec: get_recommendation("Cardboard", confidence=0.743)
    Rec-->>UI: Bin ("Yellow"), Steps, Warnings, Impact

    opt User Toggles Grad-CAM
        UI->>GC: compute_heatmap(input_tensor, class_idx=0)
        GC->>DL: GradientTape backward pass (d y_c / d A_k)
        DL-->>GC: Convolutional Gradients & Feature Maps
        GC->>GC: GAP(grads) * Activations -> ReLU -> Normalize [0, 1]
        GC->>GC: generate_overlay(raw_rgb, heatmap, alpha=0.4)
        GC-->>UI: 3-Panel Figure (Original, Heatmap, Overlay)
    end

    UI-->>User: Renders Classification Card, Charts, Advice & Grad-CAM
```

---

## 4. Preprocessing Contract Enforcement

Model evaluation and inference fail silently if preprocessing ranges do not match the training regime:
- **MobileNetV2 Contract:**
  $$\mathbf{x}_{\text{norm}} = \frac{\mathbf{x}_{\text{uint8}}}{127.5} - 1.0 \in [-1.0, 1.0]$$
  Applied via `tf.keras.applications.mobilenet_v2.preprocess_input`.
- **Custom CNN Contract:**
  $$\mathbf{x}_{\text{norm}} = \frac{\mathbf{x}_{\text{uint8}}}{255.0} \in [0.0, 1.0]$$
  Applied via standard linear scaling.

The `WastePredictor.preprocess_image()` method dynamically inspects the loaded model artifact name and automatically applies the appropriate transformation, guaranteeing consistency across both training and deployment.

---

## 5. Caching & Memory Optimization Strategy

To achieve sub-second interactive response times in Streamlit without exhausting host memory:
1. **Resource Caching (`@st.cache_resource`):**
   - Model weights and TFLite interpreters are cached globally using `@st.cache_resource(show_spinner=...)`.
   - The TensorFlow graph and TFLite memory arena are allocated exactly once per session, preventing repeated disk reads and multi-second graph recompilations.
2. **Garbage Collection & Figure Recycling:**
   - Visual plotting functions explicitly close Matplotlib figures (`plt.close(fig)`) after passing them to Streamlit to prevent canvas memory leaks.
3. **Execution Runtime Threading:**
   - Under Windows x86_64, TFLite interpreters are bound to 4 worker threads via `num_threads=4`, which benchmarking proved eliminates multi-core thread contention and yields stable **7.66 ms** latency.

---

## 6. Software Bill of Materials & Compatibility

All dependencies are pinned to ensure reproducible execution across development and evaluation environments:

| Package | Version | Justification / Compatibility Role |
|---|---|---|
| `python` | 3.10.11 | Standard stable 64-bit CPython runtime. |
| `tensorflow-intel` | 2.15.1 | Core deep learning framework with oneDNN and Keras functional API. |
| `protobuf` | 4.25.9 | Binary ABI compatible with TensorFlow 2.15 (avoids DescriptorPool errors). |
| `streamlit` | 1.35.0 | Modern interactive web application framework compatible with Protobuf 4. |
| `scikit-learn` | 1.7.2 | Evaluation metrics (Macro F1, confusion matrices, classification reports). |
| `matplotlib` | 3.10.8 | Static figure and colormap generation for Grad-CAM and distributions. |
| `seaborn` | 0.13.2 | High-level statistical visualization for confusion matrices. |
| `pillow` | 12.1.1 | Image loading, format validation, and byte stream verification. |
| `pytest` | 9.2.0 | Automated unit and integration test runner. |

