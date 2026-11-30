# EcoLens AI 2.0 — CS3202 Deep Learning Syllabus Coverage

**Course:** CS3202 Deep Learning (Semester V)  
**Scope Note:** Only architectures explicitly marked as *Implemented & Trained* or *Demonstrated* were executed in code. Other architectures (RNN, LSTM, GRU, Transformers, VAE, GAN) are documented conceptually for syllabus completeness and are **not** falsely claimed as part of the EcoLens waste classifier.

---

## Syllabus Mapping Table

| Module | Topic | Status in EcoLens AI 2.0 | Location / Reference |
|---|---|---|---|
| **Module 1** | Perceptron & MLP | **Implemented** (Classification head: `Dense(256) -> BN -> Dropout -> Dense(9)` + Track 1 MLP ablations) | `src/ecolens/models/mobilenet.py`, `run_optimization_experiments.py` |
| **Module 1** | Loss Functions | **Implemented** (Sparse Categorical Cross-Entropy, Class-Weighted Cross-Entropy, Focal Loss) | `src/ecolens/training/run_optimization_experiments.py` |
| **Module 1** | Backpropagation & Gradient Tape | **Implemented** (Keras training + `tf.GradientTape` in Grad-CAM) | `src/ecolens/explainability/gradcam.py` |
| **Module 1** | GD, SGD, Mini-Batch, Momentum, Nesterov, AdaGrad, AdaDelta, RMSprop, Adam | **Implemented & Benchmarked** (Track 1 controlled optimizer ablation on `train`/`val`) | `results/experiments/track1_ablations.csv` |
| **Module 1** | Learning-Rate Scheduling | **Implemented & Benchmarked** (Fixed, Step, Exponential, ReduceLROnPlateau, Cosine Decay) | `results/experiments/track1_ablations.csv` |
| **Module 2** | CNN Layers & Convolution Types | **Implemented** (Standard 2D Conv in Custom CNN; Depthwise Separable Conv & Inverted Residuals in MobileNetV2) | `src/ecolens/models/custom_cnn.py`, `mobilenet.py` |
| **Module 2** | Classic CNNs (AlexNet, VGGNet, GoogLeNet, ResNet) | **Conceptual Comparison** (Evolution leading to MobileNetV2 residual bottlenecks) | Section 2 below |
| **Module 2** | Regularization (L1, L2, Dropout, Early Stopping, Data Augmentation) | **Implemented & Benchmarked** (Track 1 regularization ablations + `dataset.py` augmentation) | `src/ecolens/training/dataset.py`, `track1_ablations.csv` |
| **Module 3** | RNN, Vanishing/Exploding Gradients, LSTM, GRU, Attention, Transformers | **Conceptual Reference** (Sequence modeling vs spatial CNNs; Vision Transformers as future work) | Section 3 below |
| **Module 4** | Autoencoders, Variational Autoencoders (VAE), GANs | **Conceptual Reference** (Synthetic waste augmentation & anomaly detection potential) | Section 4 below |
| **Module 5** | Quantization, Pruning, Knowledge Distillation & Edge AI | **Implemented (Quantization)** (TFLite FP32, FP16, Dynamic INT8, Full-Integer INT8); Pruning/Distillation conceptual | `src/ecolens/optimization/quantize.py`, `deployment_report.md` |
| **Module 5** | Flask & Streamlit Deployment | **Implemented (Streamlit)** + Conceptual REST API comparison (Flask/FastAPI vs Streamlit) | `app.py`, `src/ecolens/app/pages.py` |
| **Module 5** | Grad-CAM & SHAP Explainability | **Implemented** (`GradCAMExplainer` + lightweight SHAP Kernel/Gradient explanation demo) | `src/ecolens/explainability/` |
| **Module 5** | Calibration, Ethical & Responsible AI | **Implemented** (Temperature Scaling, NLL/Brier/ECE, low-confidence warnings, regional disclaimers) | `src/ecolens/evaluation/calibration.py`, `recommendations.py` |

---

## Module 1: Foundations, Optimization & Gradient Descent Variants
- **Perceptron & MLP:** A single perceptron computes $\hat{y} = \sigma(\mathbf{w}^\top \mathbf{x} + b)$ and is limited to linearly separable boundaries. Stacking hidden layers with non-linear activations (ReLU) forms a Multi-Layer Perceptron (MLP), used directly as the classification head (`1280 -> 256 -> 9`) atop MobileNetV2.
- **Full-Batch vs. Stochastic vs. Mini-Batch GD:**
  - *Batch GD* computes gradients over all $N=3,327$ training images per step (exact gradient, slow memory/compute).
  - *Stochastic GD (SGD)* updates weights after every 1 image (noisy updates, high variance).
  - *Mini-Batch GD* (`batch_size=32` in EcoLens) balances vectorized hardware efficiency with stochastic regularization.
- **Adaptive Optimizers:** Momentum and Nesterov accumulate an exponentially decaying velocity vector to accelerate through shallow ravines; AdaGrad scales learning rates inversely by cumulative squared gradients; AdaDelta and RMSprop use moving averages of squared gradients to prevent premature decay; Adam combines first-moment momentum with second-moment RMS scaling.

## Module 2: Convolutional Neural Networks & Regularization
- **AlexNet (2012) -> VGGNet (2014) -> GoogLeNet (2014) -> ResNet (2015) -> MobileNetV2 (2018):** Classic CNNs scaled depth via small $3\times 3$ filters (VGG), multi-scale inception branches (GoogLeNet), and skip connections solving degradation (ResNet). MobileNetV2 adapts residual skips into *inverted residual blocks* with *depthwise separable convolutions*, cutting FLOPs and parameter count (~2.59M vs VGG16's ~138M) for edge viability.
- **Regularization:** L1 induces sparsity; L2 penalizes large weights ($\lambda \|\mathbf{w}\|_2^2$); Dropout ($p=0.3$) prevents feature co-adaptation; Early Stopping halts before validation loss diverges; Data Augmentation expands effective training diversity without touching validation or test data.

## Module 3: Sequence Models, Attention & Transformers (Conceptual)
- **RNN, LSTM, GRU:** Recurrent networks process sequential data $h_t = f(W_h h_{t-1} + W_x x_t)$, but vanilla RNNs suffer from vanishing/exploding gradients across long horizons. LSTMs and GRUs introduce gating mechanisms (forget, input, output / reset, update) to preserve long-range context.
- **Attention & Transformers:** Self-attention computes pairwise token affinity $\text{softmax}(QK^\top / \sqrt{d_k})V$ in parallel without recurrence. Vision Transformers (ViT) patchify images into token sequences; while powerful at large scale, CNNs like MobileNetV2 remain more data-efficient on 3,327-sample datasets.

## Module 4: Generative & Representation Learning (Conceptual)
- **Autoencoders & VAEs:** Encoder-decoder bottlenecks compress inputs $\mathbf{x} \rightarrow \mathbf{z} \rightarrow \hat{\mathbf{x}}$ for denoising or out-of-distribution anomaly scoring; VAEs regularize $\mathbf{z}$ to a Gaussian prior $\mathcal{N}(\mu, \sigma^2)$ via KL divergence.
- **GANs:** Minimax adversarial training between a Generator and Discriminator could synthesize rare waste classes (e.g., `Food Organics` under varied lighting) in future work, subject to strict validation to avoid synthetic artifacts.

## Module 5: Edge AI, Explainability, Deployment & Ethics
- **Quantization:** Converts 32-bit weights/activations to FP16 or INT8, trading minimal or zero accuracy for 64%–90% size reduction.
- **Pruning & Knowledge Distillation:** *Pruning* zeros out low-magnitude weights/channels (requires sparse/structured runtime support for actual speedup); *Knowledge Distillation* trains a compact student network using soft probability targets from a larger teacher.
- **Flask vs. Streamlit:** Flask is a micro-framework for REST APIs (`/predict` JSON endpoints), whereas Streamlit enables rapid reactive Python web dashboards (`app.py`) for interactive demos.
- **Responsible AI:** Visual attributions (Grad-CAM, SHAP) are *approximate* local explanations—they do not prove semantic correctness. Calibrated uncertainty warnings and regional municipal disclaimers prevent over-reliance on automated sorting.
