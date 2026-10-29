"""Test module imports across the EcoLens AI package."""

import sys
import unittest
from pathlib import Path

# Ensure src/ is on sys.path for test discovery without requiring pip install -e .
SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


class TestPackageImports(unittest.TestCase):
    """Verify all subpackages and modules import cleanly."""

    def test_root_package_import(self):
        import ecolens
        self.assertIsNotNone(ecolens.__version__)

    def test_subpackage_imports(self):
        import ecolens.data
        import ecolens.models
        import ecolens.training
        import ecolens.evaluation
        import ecolens.explainability
        import ecolens.optimization
        import ecolens.inference
        import ecolens.utils

        self.assertIsNotNone(ecolens.data)
        self.assertIsNotNone(ecolens.models)
        self.assertIsNotNone(ecolens.training)
        self.assertIsNotNone(ecolens.evaluation)
        self.assertIsNotNone(ecolens.explainability)
        self.assertIsNotNone(ecolens.optimization)
        self.assertIsNotNone(ecolens.inference)
        self.assertIsNotNone(ecolens.utils)

    def test_utils_exports(self):
        from ecolens.utils import (
            PROJECT_ROOT,
            CONFIG_FILE,
            get_logger,
            load_config,
        )
        self.assertTrue(PROJECT_ROOT.exists())
        self.assertTrue(CONFIG_FILE.exists())
        self.assertIsNotNone(get_logger("test"))


if __name__ == "__main__":
    unittest.main()
