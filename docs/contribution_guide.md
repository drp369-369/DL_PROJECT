# EcoLens AI — Contribution & Team Workflow Guide

**Course:** CS3202 Deep Learning, Semester V  
**Project:** EcoLens AI

---

## 1. Team Responsibilities & Ownership

To ensure genuine, distributed collaboration and maintain code quality, the project work is divided among three team members:

| Team Member | Primary Focus Area | Phase 0 Responsibilities |
| :--- | :--- | :--- |
| **Member 1** | **Repository Structure & Data Pipeline** | Review and refine repository layout, data directory conventions (`data/raw`, `data/processed`, `data/manifests`), and central configuration (`configs/config.yaml`). |
| **Member 2** | **Dependencies & Modeling Configuration** | Review dependency choices in `requirements.txt`, verify environment compatibility across platforms, and maintain reproducibility conventions (random seeds, experiment logging). |
| **Member 3** | **Testing, Documentation & Integration** | Review unit testing conventions, verify documentation completeness (`architecture.md`, `README.md`), and ensure interface readiness for Streamlit application integration. |

---

## 2. Integrity & Ethics Guidelines

All contributors must adhere to strict academic and collaborative integrity:
- **Individual GitHub Identities**: Each student must use their own personal GitHub account and locally configured Git identity (`git config user.name` and `git config user.email`).
- **No Impersonation**: Never configure Git identities on behalf of teammates, commit under another student's name, or generate artificial/fake commits.
- **No Direct Pushing to Main**: All feature work must be performed on dedicated topic branches and merged exclusively through Pull Request (PR) reviews.
- **Explicit Review**: Each student must submit their PR and have it reviewed and approved by at least one other teammate prior to merging.

---

## 3. Local Environment Setup

### 3.1 Prerequisites
- Python **3.10.x** (TensorFlow wheels on Windows offer optimal stability on 3.10).
- Git installed and configured.

### 3.2 Step-by-Step Installation
1. Clone the repository:
   ```bash
   git clone https://github.com/<your-org-or-user>/EcoLens-AI.git
   cd EcoLens-AI
   ```
2. Create and activate a virtual environment:
   ```bash
   # Windows (PowerShell)
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1

   # Linux / macOS
   python3 -m venv .venv
   source .venv/bin/activate
   ```
3. Install dependencies:
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   pip install -e .
   ```
4. Verify environment with the test suite:
   ```bash
   python -m unittest discover tests
   # or with pytest:
   pytest tests
   ```

---

## 4. Git Branching & Pull Request Workflow

```
main ───────────────┬───────────────────────▲───
                    │                       │
feature/member1 ────┴── [commits] ── [PR] ──┤ (Reviewed by Member 2/3)
```

### 4.1 Branch Naming Conventions
- `feature/<short-topic>`: For new capabilities (e.g., `feature/data-loader`, `feature/mobilenet-pipeline`).
- `fix/<short-topic>`: For bug fixes or patch work (e.g., `fix/path-resolution`).
- `docs/<short-topic>`: For documentation additions (e.g., `docs/update-experiment-log`).

### 4.2 Branch Workflow Steps
1. Fetch latest changes from `main`:
   ```bash
   git checkout main
   git pull origin main
   ```
2. Create a new branch:
   ```bash
   git checkout -b feature/data-pipeline
   ```
3. Implement changes, following modular guidelines and writing corresponding tests.
4. Run pre-commit checks:
   - Run tests: `python -m unittest discover tests`
   - Check git status to ensure no datasets, checkpoints, or secrets are staged:
     ```bash
     git status
     ```
5. Commit with clear, descriptive commit messages:
   ```bash
   git add src/ecolens/data/loader.py tests/test_data.py
   git commit -m "feat(data): implement RealWaste dataset loader and split generator"
   ```
6. Push to remote:
   ```bash
   git push -u origin feature/data-pipeline
   ```
7. Open a Pull Request on GitHub. Assign teammates as reviewers.
8. Address review feedback, ensure tests pass in CI/local, and squash/merge upon approval.

---

## 5. Coding Standards & Best Practices

1. **Path Independence**: Always import canonical paths from `ecolens.utils.paths` or use `pathlib.Path`. Never hardcode absolute strings like `C:\Users\...`.
2. **Deterministic Seed**: Always use `random_seed: 42` from `configs/config.yaml` for data shuffling, train-test splits, and weight initialization.
3. **No Secrets / Machine Files**: Keep `.env`, `.venv`, `.ipynb_checkpoints`, and OS artifacts out of version control. Ensure `.gitignore` is never bypassed with `-f`.
4. **Logging**: Use `get_logger(__name__)` from `ecolens.utils.logger` rather than ad-hoc `print()` statements.
