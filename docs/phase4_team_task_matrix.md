# EcoLens AI — Phase 4 Team Task Allocation & Responsibility Matrix

**Course:** CS3202 Deep Learning, Semester V  
**Project:** EcoLens AI — Explainable Smart Waste Classification and Intelligent Recycling Assistant  
**Team Composition:** 3 Undergraduate Students  
**Document Purpose:** Define individual ownership, accountability, peer-review gates, and deliverables for Phase 4 execution.

---

## 1. Team Role Allocation

| Member Name | Primary Role | Domain Responsibilities |
|---|---|---|
| **Student Member 1** | **Data Architect & Backend QA** | Dataset integrity verification, input validation pipelines, recycling guidance rules engine, test suite design, documentation review. |
| **Student Member 2** | **ML & Optimization Engineer** | Keras/TFLite model interfaces, inference latency benchmarking, edge deployment profiling, technical architecture documentation. |
| **Student Member 3** | **Full-Stack Lead & UI/UX Engineer** | Streamlit application development, Grad-CAM integration, visual component design, academic report synthesis, presentation preparation. |

---

## 2. Phase 4 Task and Deliverables Breakdown

| Work Package | Task Description | Lead Owner | Reviewer / Sign-off | Status | Target Deliverable |
|---|---|---|---|---|---|
| **WP 4.1** | Repository Audit & Integration Plan | Member 1 | Member 2 & 3 | **Completed** | `docs/phase4_preimplementation_audit.md` |
| **WP 4.2** | Team Task & Responsibility Matrix | Member 3 | Member 1 & 2 | **Completed** | `docs/phase4_team_task_matrix.md` |
| **WP 4.3** | Intelligent Recycling Assistant Module | Member 1 | Member 3 | **In Progress** | `src/ecolens/app/recommendations.py` |
| **WP 4.4** | UI Architecture & Reusable Components | Member 3 | Member 2 | **In Progress** | `src/ecolens/app/components.py`, `visualization.py` |
| **WP 4.5** | Multi-Page Streamlit App Construction | Member 3 | Member 1 | **Scheduled** | `app.py`, `src/ecolens/app/pages.py` |
| **WP 4.6** | Inference Engine & Caching Integration | Member 2 | Member 3 | **Scheduled** | Cached `WastePredictor` & `GradCAMExplainer` |
| **WP 4.7** | Model Comparison & Transparency Dashboards | Member 2 | Member 1 | **Scheduled** | Interactive evaluation & benchmark tabs |
| **WP 4.8** | Phase 4 Test Suite Development | Member 1 | Member 2 | **Scheduled** | `tests/test_phase4_app.py` |
| **WP 4.9** | User Operational Guide | Member 3 | Member 1 | **Scheduled** | `docs/user_guide.md` |
| **WP 4.10** | Technical Architecture Document | Member 2 | Member 3 | **Scheduled** | `docs/technical_architecture.md` |
| **WP 4.11** | Test Execution Report | Member 1 | Member 2 & 3 | **Scheduled** | `docs/phase4_test_report.md` |
| **WP 4.12** | Academic Final Project Report (23 Sections) | All (Lead: 3) | Peer Reviewed | **Scheduled** | `docs/final_project_report.md` |
| **WP 4.13** | Academic Presentation Outline (12–15 Slides) | Member 2 | Member 1 & 3 | **Scheduled** | `docs/final_presentation_outline.md` |
| **WP 4.14** | Comprehensive Viva Q&A Guide (35+ Questions) | Member 1 | Member 2 & 3 | **Scheduled** | `docs/viva_questions.md` |
| **WP 4.15** | README.md Final Polish & Integration | Member 3 | Member 1 & 2 | **Scheduled** | `README.md` |

---

## 3. Peer Review and Sign-off Gates

To maintain strict code quality and academic honesty, each milestone must pass formal review gates:

1. **Gate 1 — Metric and Limitation Consistency:**
   - *Requirement:* All dashboards, reports, and UI callouts must cite exact empirical figures ($61.85\%$ accuracy for MobileNetV2, $40.81\%$ for Custom CNN, $0.0328$ recall for Food Organics).
   - *Gatekeeper:* Member 1.
2. **Gate 2 — Application Resilience and Safety:**
   - *Requirement:* The Streamlit application must never raise an unhandled exception or crash when fed corrupt files, non-images, or invalid inputs.
   - *Gatekeeper:* Member 2.
3. **Gate 3 — Test Suite Verification:**
   - *Requirement:* All unit, integration, and UI component tests must pass cleanly in `pytest` with zero failures.
   - *Gatekeeper:* Member 1.
4. **Gate 4 — Academic Report Rigor:**
   - *Requirement:* Complete 23-section report with genuine methodology, mathematical formulas, and real citations without LLM hallucinations.
   - *Gatekeeper:* All Members.

