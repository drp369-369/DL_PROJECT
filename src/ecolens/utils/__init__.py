"""Shared utilities for configuration loading, pathlib-based paths, and logging."""
from ecolens.utils.paths import (
    PROJECT_ROOT,
    CONFIGS_DIR,
    CONFIG_FILE,
    DATA_DIR,
    DATA_RAW_DIR,
    DATA_PROCESSED_DIR,
    DATA_MANIFESTS_DIR,
    ARTIFACTS_DIR,
    ARTIFACTS_MODELS_DIR,
    RESULTS_DIR,
    RESULTS_METRICS_DIR,
    RESULTS_FIGURES_DIR,
    RESULTS_BENCHMARKS_DIR,
    DOCS_DIR,
    TESTS_DIR,
)
from ecolens.utils.logger import get_logger, setup_logging
from ecolens.utils.config import load_config

__all__ = [
    "PROJECT_ROOT",
    "CONFIGS_DIR",
    "CONFIG_FILE",
    "DATA_DIR",
    "DATA_RAW_DIR",
    "DATA_PROCESSED_DIR",
    "DATA_MANIFESTS_DIR",
    "ARTIFACTS_DIR",
    "ARTIFACTS_MODELS_DIR",
    "RESULTS_DIR",
    "RESULTS_METRICS_DIR",
    "RESULTS_FIGURES_DIR",
    "RESULTS_BENCHMARKS_DIR",
    "DOCS_DIR",
    "TESTS_DIR",
    "get_logger",
    "setup_logging",
    "load_config",
]
