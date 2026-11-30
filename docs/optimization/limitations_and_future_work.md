# EcoLens AI 2.0 — Limitations, Future Work & Team Contribution Plan

## 1. Honest Technical Limitations
1. **Single-Object Classification Assumption:** Both MobileNetV2 and Custom CNN assume one dominant waste item per photo; cluttered multi-object bins require object detection first.
2. **Remaining `Food Organics` Confusion:** Although recall improved over 10x (`3.28% -> 34.43%`, F1 `0.0635 -> 0.5000`), `24/61` food items are still confused with `Miscellaneous Trash` and `12/61` with `Vegetation`.
3. **Dataset Domain & Regional Scope:** RealWaste (`4,752` images) reflects Australian municipal waste appearance and studio-lit backgrounds. Regional guidance in the app is advisory and not legally authoritative.
4. **Approximate Explainability:** Grad-CAM and Spatial Kernel-SHAP provide local visual approximations; neither proves causal reasoning or semantic understanding.
5. **Target Hardware:** Benchmarks were measured on Windows x86_64 CPU only; microcontroller/SBC deployment requires on-device testing.

## 2. Prioritized Future Work
1. **Multi-Object Detection (YOLOv8n / SSD):** Detect and crop multiple waste items in cluttered bins before classification.
2. **Data-Centric Food Organics Expansion:** Collect clean, unpackaged food-waste samples under varied lighting rather than relying solely on loss weighting.
3. **Hardware-in-the-Loop Profiling:** Benchmark `model_full_int8.tflite` on Raspberry Pi 5 / Android NNAPI.

## 3. Genuine Team Contribution Plan (3 Members)
*(Note: No commits should be fabricated; each member must author, test, review, and push their own work.)*

| Member | Assigned EcoLens 2.0 Modules | Deliverables & Peer Review |
|---|---|---|
| **Aditi Singh** (Data & QA Lead) | `src/ecolens/app/recommendations.py`, `tests/test_ecolens_2_0.py`, `docs/optimization/baseline_audit.md` | Regional guidance rules (India/AU/USA/EU), calibration & UI tests, PR review of Jeevith's training/quantization changes. |
| **Jeevith P** (ML & Edge Lead) | `src/ecolens/training/run_optimization_experiments.py`, `src/ecolens/optimization/quantize.py`, `src/ecolens/evaluation/calibration.py` | Track 1 & 2 experiments, Temperature Scaling, Full-Integer INT8 export, PR review of UI/explainability code. |
| **drp369-369** (Full-Stack & XAI Lead) | `app.py`, `src/ecolens/app/pages.py`, `src/ecolens/explainability/shap_demo.py`, `docs/optimization/syllabus_coverage.md` | Camera input, regional selector UI, SHAP demo integration, CS3202 syllabus page, PR review of QA tests & docs. |
