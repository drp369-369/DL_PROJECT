# EcoLens AI 2.0 — Edge Optimization & Deployment Report (Stage F)

**Model:** `exp_mobilenet_extended` (`artifacts/experiments/exp_mobilenet_extended/`)  
**Benchmark Environment:** Windows x86_64 CPU, 4 threads, `batch_size=1`, `[224, 224, 3]`, 10 warmup + 50 timed runs.  
**Full-Integer INT8 Calibration:** Strictly 100 samples from `train_manifest.csv`.

---

## 1. Deployment Comparison Table (`N = 713` Test Set)

| Variant | File Size | Size Reduction | Test Accuracy | Macro F1 | Food Organics Recall | Median Latency (ms) | Throughput (FPS) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Keras FP32 | 26.97 MB | 0.0% | 71.67% | 0.6949 | 0.3443 | — | — |
| TFLite FP32 | 9.72 MB | 64.0% | 71.67% | 0.6949 | 0.3443 | 9.64 ms | 103.73 FPS |
| **TFLite FP16** | **4.90 MB** | **81.8%** | **71.95%** | **0.6980** | **0.3443** | **9.60 ms** | **104.19 FPS** |
| TFLite Dynamic INT8 | 2.71 MB | 90.0% | 71.81% | 0.6933 | 0.3115 | 121.81 ms | 8.21 FPS |
| **TFLite Full-Integer INT8** | **2.91 MB** | **89.2%** | **70.55%** | **0.6821** | **0.3443** | **7.36 ms** | **135.86 FPS** |

---

## 2. Full-Integer INT8 Tensor & Operator Verification

Inspected directly via `tf.lite.Interpreter` on `model_full_int8.tflite`:
- **Input Tensor:** `dtype = int8`, quantization `(scale = 0.0078431377, zero_point = -1)`
- **Output Tensor:** `dtype = int8`, quantization `(scale = 0.00390625, zero_point = -128)`
- **Verified Built-in Ops (`8` distinct ops):** `ADD`, `CONV_2D`, `DELEGATE`, `DEPTHWISE_CONV_2D`, `FULLY_CONNECTED`, `MEAN`, `PAD`, `SOFTMAX`.

## 3. Deployment Scope & Caveats
- **Desktop/Server Edge:** `TFLite FP16` (`4.90 MB`, `71.95%` accuracy, `9.60 ms`) offers the highest accuracy-to-size ratio, while `TFLite Full-Integer INT8` (`2.91 MB`, `7.36 ms`, `135.86 FPS`) achieves the lowest CPU latency with only `1.12%` accuracy drop.
- **Unvalidated Hardware:** ESP32, ARM Cortex-M, Raspberry Pi, and Coral Edge TPU compatibility is **not claimed** without on-target benchmarking.
- **Pruning & Distillation:** Covered conceptually in `docs/optimization/syllabus_coverage.md`; not claimed as speedup/size gains without measurement.
