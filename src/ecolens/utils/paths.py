"""Pathlib-based path resolution for EcoLens AI.

Ensures fully reproducible, machine-independent file paths relative to the repository root.
No user-specific or machine-specific absolute paths are hardcoded.
"""

from pathlib import Path
from typing import Dict


def get_project_root() -> Path:
    """Resolve and return the absolute root directory of the EcoLens AI repository."""
    # src/ecolens/utils/paths.py -> 3 levels up is src/ -> 4 levels up is repository root
    return Path(__file__).resolve().parent.parent.parent.parent


# Canonical Repository Paths
PROJECT_ROOT: Path = get_project_root()
CONFIGS_DIR: Path = PROJECT_ROOT / "configs"
CONFIG_FILE: Path = CONFIGS_DIR / "config.yaml"

# Data Directories
DATA_DIR: Path = PROJECT_ROOT / "data"
DATA_RAW_DIR: Path = DATA_DIR / "raw"
DATA_PROCESSED_DIR: Path = DATA_DIR / "processed"
DATA_MANIFESTS_DIR: Path = DATA_DIR / "manifests"

# Source & Notebooks
SRC_DIR: Path = PROJECT_ROOT / "src"
ECOLENS_PKG_DIR: Path = SRC_DIR / "ecolens"
NOTEBOOKS_DIR: Path = PROJECT_ROOT / "notebooks"

# Artifacts & Checkpoints
ARTIFACTS_DIR: Path = PROJECT_ROOT / "artifacts"
ARTIFACTS_MODELS_DIR: Path = ARTIFACTS_DIR / "models"

# Results & Benchmarks
RESULTS_DIR: Path = PROJECT_ROOT / "results"
RESULTS_METRICS_DIR: Path = RESULTS_DIR / "metrics"
RESULTS_FIGURES_DIR: Path = RESULTS_DIR / "figures"
RESULTS_BENCHMARKS_DIR: Path = RESULTS_DIR / "benchmarks"

# Documentation, Tests & Presentation
DOCS_DIR: Path = PROJECT_ROOT / "docs"
TESTS_DIR: Path = PROJECT_ROOT / "tests"
PRESENTATION_DIR: Path = PROJECT_ROOT / "presentation"


def get_path_manifest() -> Dict[str, Path]:
    """Return dictionary of canonical directories for inspection and validation."""
    return {
        "project_root": PROJECT_ROOT,
        "configs": CONFIGS_DIR,
        "data_raw": DATA_RAW_DIR,
        "data_processed": DATA_PROCESSED_DIR,
        "data_manifests": DATA_MANIFESTS_DIR,
        "artifacts_models": ARTIFACTS_MODELS_DIR,
        "results_metrics": RESULTS_METRICS_DIR,
        "results_figures": RESULTS_FIGURES_DIR,
        "results_benchmarks": RESULTS_BENCHMARKS_DIR,
        "docs": DOCS_DIR,
        "tests": TESTS_DIR,
        "notebooks": NOTEBOOKS_DIR,
        "presentation": PRESENTATION_DIR,
    }


def ensure_project_directories() -> None:
    """Create missing project directories if they do not exist."""
    for path in get_path_manifest().values():
        path.mkdir(parents=True, exist_ok=True)
