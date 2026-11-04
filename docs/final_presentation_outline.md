# EcoLens AI — Final Academic Presentation Slide Deck Outline

**Course:** CS3202 Deep Learning, Semester V  
**Project:** EcoLens AI — Explainable Smart Waste Classification and Intelligent Recycling Assistant  
**Format:** 12–15 Slide Academic Defense Presentation  
**Estimated Time:** 15–20 Minutes

---

### Slide 1: Title & Team Introduction
- **Slide Title:** EcoLens AI: Explainable Smart Waste Classification and Intelligent Recycling Assistant
- **Subtitle:** CS3202 Deep Learning Course Project — Semester V Final Defense
- **Team Members & Roles:**
  - Student Member 1: Data Architect & Backend QA
  - Student Member 2: ML & Optimization Engineer
  - Student Member 3: Full-Stack Lead & UI/UX Engineer
- **Presenter Notes:** Welcome the evaluators. State that EcoLens AI tackles municipal recycling contamination by uniting transfer learning, visual explainability via Grad-CAM, edge quantization, and an intelligent guidance assistant.
- **Visual:** Clean EcoLens logo with an overlay of 9 waste class icons and project badges.

---

### Slide 2: The Problem: The Global Recycling Crisis
- **Key Points:**
  - 3.4 billion metric tons of municipal solid waste projected by 2050.
  - High contamination in curbside recycling bins leads to entire truckloads diverted to landfills.
  - Manual sorting is error-prone, hazardous, and hindered by complex consumer packaging rules.
- **Presenter Notes:** Emphasize that improper sorting turns recyclable commodities into landfill waste, driving greenhouse emissions. Consumers want to recycle properly but lack immediate, actionable guidance at the bin.
- **Visual:** Flowchart showing contaminated vs clean recycling streams, and landfill methane impact.

---

### Slide 3: Project Objectives & System Overview
- **Key Objectives:**
  1. Train and evaluate deep convolutional models on the naturalistic **RealWaste** dataset.
  2. Implement an explainable AI pipeline using **Grad-CAM** to inspect model attention.
  3. Optimize neural network footprints via **TensorFlow Lite** post-training quantization.
  4. Deploy an interactive **Streamlit** application featuring an Intelligent Recycling Assistant.
- **Presenter Notes:** Frame our approach as a complete end-to-end engineering solution, not merely an isolated Kaggle notebook experiment.
- **Visual:** 4-tier system architecture diagram showing Ingestion, Deep Learning, Interpretability, and Streamlit UI.

---

### Slide 4: RealWaste Benchmark Dataset & Data Auditing
- **Key Points:**
  - **Dataset Origin:** RealWaste dataset from Australian municipal research (Sheng et al., 2023).
  - **Data Scale:** 4,106 clean, verified RGB images across 9 classes.
  - **Leak-Free Partitioning:** 2,915 train (71.0%), 478 val (11.6%), and 713 held-out test (17.4%) with fixed seed 42.
  - **Input Preprocessing:** Standardized $224 \times 224 \times 3$ resolution; $[-1.0, 1.0]$ for MobileNetV2, $[0.0, 1.0]$ for Custom CNN.
- **Presenter Notes:** Emphasize data hygiene: we performed SHA-256 deduplication and kept the 713 test images strictly isolated during all hyperparameter tuning.
- **Visual:** Class distribution horizontal bar chart showing sample counts from Metal (790) to Vegetation (261).

---

### Slide 5: Baseline Architecture: Custom CNN Trained from Scratch
- **Key Points:**
  - **Topology:** 4 sequential Conv2D-BN-ReLU-MaxPool blocks ($32 \rightarrow 64 \rightarrow 128 \rightarrow 256$ filters).
  - **Classification Head:** Global Average Pooling $\rightarrow$ Dense(128, ReLU) $\rightarrow$ Dropout(0.4) $\rightarrow$ Dense(9, Softmax).
  - **Parameters:** 491,721 parameters; 5.72 MB disk footprint.
  - **Baseline Test Performance:** 40.81% accuracy, 0.3474 Macro F1 on held-out test split ($N=713$).
- **Presenter Notes:** Explain why a scratch CNN plateaus around 40%: 2,915 training images are insufficient to learn generalized visual representations for diverse deformed waste.
- **Visual:** Layer diagram of the Custom CNN.

---

### Slide 6: Transfer Learning: Two-Stage MobileNetV2
- **Key Points:**
  - **Backbone:** ImageNet-pretrained MobileNetV2 with inverted residual depthwise separable convolutions.
  - **Two-Stage Training:**
    - *Stage A (Warmup):* Frozen backbone, training only GAP + Dropout(0.3) + Dense(9) with Adam $\eta = 10^{-3}$ for 10 epochs.
    - *Stage B (Fine-Tuning):* Unfrozen upper layers (block 14+) with lower learning rate $\eta = 10^{-5}$ for 10 epochs; BatchNormalization layers retained in inference mode.
  - **Parameters:** 2,589,257 parameters; 26.97 MB Keras checkpoint.
- **Presenter Notes:** Detail the importance of retaining BatchNormalization in inference mode to avoid corrupting ImageNet moving statistics during fine-tuning.
- **Visual:** Diagram of inverted residual block and the two-stage training timeline.

---

### Slide 7: Controlled Evaluation: Baseline vs MobileNetV2
- **Key Metrics Table ($N=713$ Held-Out Test Set):**
  - **Test Accuracy:** Custom CNN **40.81%** vs MobileNetV2 **61.85%** (+21.04% gain).
  - **Macro Precision:** 0.4399 vs **0.7188** (+0.2789).
  - **Macro Recall:** 0.4124 vs **0.6147** (+0.2023).
  - **Macro F1-Score:** 0.3474 vs **0.5826** (+0.2352).
  - **Weighted F1-Score:** 0.3334 vs **0.6036** (+0.2702).
- **Presenter Notes:** Highlight that Macro F1 was mathematically verified against the unweighted mean of per-class F1 scores. Transfer learning provides substantial gains across every metric.
- **Visual:** Side-by-side grouped bar chart comparing Accuracy, Precision, Recall, and F1.

---

### Slide 8: Per-Class Performance & Error Analysis
- **Key Highlights:**
  - **Top Performers:** Vegetation (F1: 0.8738), Cardboard (F1: 0.7351), Metal (F1: 0.7152), Textile Trash (F1: 0.7000).
  - **Challenging Classes:** Miscellaneous Trash (F1: 0.5087), Plastic (F1: 0.5362).
  - **Critical Limitation — Food Organics:**
    - Precision: **1.0000**, Recall: **0.0328** (3.28%), F1: **0.0635**.
    - Out of 61 true food items, 45 were misclassified as Vegetation and 13 as Miscellaneous Trash.
- **Presenter Notes:** Demonstrate academic honesty by discussing the Food Organics limitation directly: food scraps in RealWaste share organic textures with vegetation and are often enclosed in packaging.
- **Visual:** Normalized confusion matrix heatmap for MobileNetV2.

---

### Slide 9: Explainable AI: Grad-CAM Visual Attribution
- **Methodology & Implementation:**
  - Applied to the terminal expansion layer `out_relu` ($7 \times 7 \times 1280$).
  - Overcame nested Keras functional model disconnections by implementing dynamic feature extractor and head sub-models.
  - Computed spatial gradients via `tf.GradientTape` and global-average-pooled across channels.
- **Attribution Findings:**
  - Cardboard: Attends to fluted edges and corrugated fiber patterns.
  - Metal: Activates sharply on specular light reflections and can pull-tabs.
  - Food Organics: Explains why food items were confused with vegetation due to background soil/mulch.
- **Presenter Notes:** Explain that Grad-CAM helps debug model reasoning and proves the network is not relying on spurious edge artifacts.
- **Visual:** 3-panel Grad-CAM visualization (Input, Heatmap, Superimposed Overlay).

---

### Slide 10: Edge Optimization: TensorFlow Lite Quantization
- **Quantization Schemes:**
  - **FP32 TFLite:** 9.72 MB (-64% size vs Keras).
  - **Float16 TFLite:** 4.90 MB (-81.8% size vs Keras).
  - **Dynamic Range INT8:** 2.71 MB (-90.0% size vs Keras).
- **CPU Latency Benchmarks (Windows x86 CPU, 4 Threads, 100 Iterations):**
  - MobileNetV2 Keras: 151.96 ms (6.58 FPS).
  - MobileNetV2 Dynamic INT8: 88.24 ms (11.33 FPS).
  - MobileNetV2 FP32 / Float16: **7.66 ms** (**130.6 FPS**, 19.8x speedup).
- **Presenter Notes:** Clarify why Float16 is faster than INT8 on desktop CPUs: XNNPACK AVX2 vector SIMD executes native floats faster than runtime INT8 dequantization.
- **Visual:** Dual-axis chart comparing Model Size (MB) vs Median Latency (ms).

---

### Slide 11: Interactive Streamlit Web Application
- **Application Capabilities:**
  - Multi-page navigation (Home, Classification, Model Comparison, Transparency).
  - Real-time image upload (JPG/PNG $\le 10$ MB) with robust validation.
  - Pre-loaded benchmark sample picker for instant demonstration.
  - Live model switching between Keras and TFLite variants.
  - Interactive Grad-CAM controls (target class selection, colormaps, alpha overlay slider).
- **Presenter Notes:** Explain how `@st.cache_resource` ensures models load once and predictions return in milliseconds.
- **Visual:** Screenshots of the Streamlit Classification page and Grad-CAM panel.

---

### Slide 12: The Intelligent Recycling Assistant
- **Rule-Based Guidance Features:**
  - **Primary Bin Assignment:** Direct mapping to Yellow, Green FOGO, Blue, or Red bins.
  - **Preparation Steps:** Actionable advice (e.g. rinse jars, flatten cardboard, bale foil).
  - **Contamination Prevention:** Flags pizza box grease, plastic bags in recycling, battery fire hazards.
  - **Safety Thresholds:** Flags low confidence ($<50\%$) and Food Organics warnings.
  - **Municipal Disclaimer:** Informs users that local municipal sorting regulations take precedence.
- **Presenter Notes:** Emphasize that classification alone is not enough—translating predictions into proper sorting behavior is what actually prevents contamination.
- **Visual:** Card mockup showing the Intelligent Recycling Assistant guidance.

---

### Slide 13: Software Engineering & Quality Assurance
- **Testing Rigor:**
  - Automated `pytest` test suite with **43 passing tests** (100% pass rate in 63.44s).
  - Covers configuration, paths, model shapes, preprocessing contracts, Phase 3 metrics, and Phase 4 UI components.
  - Includes defensive tests for 0-byte uploads, corrupt bytes, unsupported formats, and fallback handlers.
- **Presenter Notes:** Conclude that the repository is thoroughly tested, leak-free, and adheres to production software engineering standards.
- **Visual:** Terminal screenshot showing `43 passed in 63.44s`.

---

### Slide 14: Limitations, Ethical Scope & Future Roadmap
- **Current Limitations:**
  - 61.85% accuracy on naturalistic waste; Food Organics recall deficit (3.28%).
  - RealWaste geographical bias (Australian packaging).
- **Future Roadmap:**
  - Full integer INT8 quantization with calibration dataset for microcontrollers (Cortex-M).
  - Multimodal sensors (near-infrared NIR + weight scales) for smart bin sorting.
  - Multi-object detection via YOLOv8 for cluttered waste receptacles.
- **Presenter Notes:** Reiterate ethical boundaries: this is an educational prototype, not certified for hazardous waste sorting.
- **Visual:** Roadmap timeline toward production smart waste bins.

---

### Slide 15: Conclusion & Q&A
- **Summary Takeaways:**
  - MobileNetV2 transfer learning achieves 61.85% test accuracy and 0.5826 Macro F1.
  - Grad-CAM demystifies model reasoning on complex waste textures.
  - TFLite achieves a 90% size reduction (2.71 MB) and 7.66 ms CPU latency.
  - Full-stack Streamlit app delivers an accessible, explainable recycling assistant.
- **Open for Questions:** Thank the faculty and examiners.
- **Presenter Notes:** Invite questions from the viva examiners.

