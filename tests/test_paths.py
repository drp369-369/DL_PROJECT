"""Test pathlib-based directory paths and machine independence."""

import sys
import unittest
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ecolens.utils.paths import (
    PROJECT_ROOT,
    CONFIGS_DIR,
    DATA_RAW_DIR,
    DATA_PROCESSED_DIR,
    DATA_MANIFESTS_DIR,
    ARTIFACTS_MODELS_DIR,
    RESULTS_METRICS_DIR,
    RESULTS_FIGURES_DIR,
    RESULTS_BENCHMARKS_DIR,
    DOCS_DIR,
    TESTS_DIR,
    NOTEBOOKS_DIR,
    PRESENTATION_DIR,
    get_path_manifest,
)


class TestProjectPaths(unittest.TestCase):
    """Verify that all canonical repository paths exist and are pathlib Path objects."""

    def test_project_root_structure(self):
        self.assertTrue(PROJECT_ROOT.is_dir(), "Project root directory must exist.")
        self.assertTrue((PROJECT_ROOT / "configs").is_dir())
        self.assertTrue((PROJECT_ROOT / "src").is_dir())
        self.assertTrue((PROJECT_ROOT / "docs").is_dir())
        self.assertTrue((PROJECT_ROOT / "tests").is_dir())

    def test_canonical_manifest_directories(self):
        manifest = get_path_manifest()
        for key, p in manifest.items():
            self.assertIsInstance(p, Path, f"{key} must be a pathlib.Path instance.")
            self.assertTrue(p.exists(), f"Directory {p} should exist on disk.")

    def test_no_hardcoded_user_paths(self):
        manifest = get_path_manifest()
        for key, p in manifest.items():
            p_str = str(p)
            # Ensure paths are derived from project root, not hardcoded strings in code
            self.assertTrue(
                p_str.startswith(str(PROJECT_ROOT)),
                f"Path {key} ({p_str}) must be inside PROJECT_ROOT ({PROJECT_ROOT})",
            )


if __name__ == "__main__":
    unittest.main()
