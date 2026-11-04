# EcoLens AI — Model Card

## Model Overview
- **Project:** EcoLens AI — Explainable Smart Waste Classification & Intelligent Recycling Assistant
- **Course:** CS3202 Deep Learning, Semester V
- **Architectures:**
  1. `Custom CNN`: 4 Conv2D blocks (Conv-BN-Mish-MaxPool) + GAP + Dense(128) + Dense(9) (Baseline)
  2. `EcoLens_MobileNetV2`: Inverted residual bottlenecks with linear bottleneck feature extractor + GAP + Dense(256) + BatchNorm + Dropout(0.3) + Dense(9, Softmax) (Transfer Learning)
  3. `TFLite Optimized`: FP32, Dynamic-Range INT8, and Float16 Quantized Edge Deployments

## Intended Use
- **Primary Use:** Automated classification of municipal solid waste into 9 canonical categories to assist waste sorting and provide disposal/recycling recommendations.
- **Edge Deployment:** Real-time on-device inference via TensorFlow Lite within resource-constrained edge systems and mobile devices.
- **Explainability:** Transparent spatial visual attribution via Grad-CAM highlighting discriminative object regions to prevent blind reliance on predictions.

## Training Data & Preprocessing Contract
- **Dataset:** RealWaste (3,327 training samples, 712 validation samples, 713 held-out test samples).
- **Canonical Class Mapping (0–8):**
  - 0: Cardboard
  - 1: Food Organics
  - 2: Glass
  - 3: Metal
  - 4: Miscellaneous Trash
  - 5: Paper
  - 6: Plastic
  - 7: Textile Trash
  - 8: Vegetation
- **Preprocessing Modes:**
  - Custom CNN: Linear rescaling to $[0.0, 1.0]$ via $x / 255.0$.
  - MobileNetV2: ImageNet normalization to $[-1.0, 1.0]$ via `tf.keras.applications.mobilenet_v2.preprocess_input`.

## Quantitative Performance Comparison

Evaluated on the exact held-out test manifest ($N=713$, 0 split overlap):

| Metric | Custom CNN Baseline | MobileNetV2 Transfer | MobileNetV2 TFLite FP32 | MobileNetV2 TFLite INT8 | MobileNetV2 TFLite FP16 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Test Accuracy** | 40.81% | **61.85%** | 61.85% | 60.17% | **62.13%** |
| **Macro Precision** | 0.4399 | **0.7188** | 0.7188 | 0.7142 | **0.7231** |
| **Macro Recall** | 0.4124 | **0.6147** | 0.6147 | 0.6011 | **0.6190** |
| **Macro F1-Score** | 0.3474 | **0.5826** | 0.5826 | 0.5623 | **0.5875** |
| **Weighted F1-Score** | 0.3334 | 0.6036 | 0.6036 | 0.5862 | 0.6081 |
| **Parameters** | 491,721 | 2,589,257 | 2,589,257 | 2,589,257 | 2,589,257 |
| **Disk Size** | 5.72 MB | 26.97 MB | 9.72 MB (-64.0%) | **2.71 MB (-90.0%)** | 4.90 MB (-81.8%) |
| **Cold Load Time** | 1,617.75 ms | 10,979.02 ms | 10.33 ms | **3.40 ms** | 22.09 ms |
| **CPU Median Latency (4 threads)** | 32.37 ms | 151.96 ms | **7.67 ms** | 88.24 ms | **7.66 ms** |
| **CPU Mean $\pm$ Std Latency** | $32.81 \pm 1.44$ ms | $153.48 \pm 6.70$ ms | $\mathbf{7.76 \pm 0.25}$ ms | $92.02 \pm 21.89$ ms | $\mathbf{7.74 \pm 0.24}$ ms |
| **Throughput (FPS)** | 30.90 FPS | 6.58 FPS | **130.44 FPS** | 11.33 FPS | **130.58 FPS** |

## Key Insights & Error Analysis
1. **Transfer Learning Gain:** Initializing MobileNetV2 with ImageNet features yields a **+21.04% absolute accuracy boost** and **+0.2352 Macro F1** improvement over training from scratch on 3,327 samples.
2. **Per-Class Breakdown:** Classes with high texture distinctiveness (Vegetation F1: 0.6535, Textile Trash F1: 0.6880, Cardboard F1: 0.7227, Plastic F1: 0.7127, Paper F1: 0.7097) achieved strong recognition. Ambiguities remain for Food Organics (often obscured by food packaging in RealWaste) and Miscellaneous Trash.
3. **Edge Optimization Trade-off & Tested Deployment Targets:**
   - **Tested Runtime & Hardware:** Standard x86_64 CPU (Windows 11, AMD/Intel AVX2/FMA instructions, Python 3.10 / TensorFlow Lite runtime with XNNPACK delegate active, 4 CPU threads).
   - **Float16 & FP32 TFLite:** Yield optimal CPU throughput (**130.4–130.6 FPS**, median **~7.66 ms** latency, ~19.8x faster than Keras).
   - **Dynamic-Range INT8 Quantization:** Achieves maximum compression (**2.71 MB, 90.0% reduction**), but exhibits higher CPU latency (**88.24 ms**) due to software-level dynamic quantization/dequantization of activations during execution.
   - **Deployment Boundaries:** Dynamic-range quantization is suitable for mobile devices and desktop clients. It is **not** supported on bare-metal microcontrollers (which lack floating-point execution and strictly require full-integer INT8 quantization). Full-integer quantization was not implemented in this phase.

## Limitations & Ethical Considerations
- **Tested Hardware Scope:** Only x86_64 desktop CPU execution has been empirically measured and validated. Edge TPU, mobile ARM chips, and microcontrollers have not been tested.
- **Grad-CAM Interpretation:** Grad-CAM provides visual correlation and saliency attribution, not definitive causal proof of reasoning.
- **Safety Fallback:** Ambiguous items (confidence below threshold $\tau=0.45$) must route to general disposal or human review to prevent recycling contamination.

