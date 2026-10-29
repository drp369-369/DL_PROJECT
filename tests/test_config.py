"""Test configuration loading, schema consistency, and domain dictionaries."""

import sys
import unittest
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ecolens.utils.paths import CONFIG_FILE


class TestConfiguration(unittest.TestCase):
    """Verify configuration file exists and contains essential schema keys."""

    EXPECTED_CLASSES = [
        "Cardboard",
        "Food Organics",
        "Glass",
        "Metal",
        "Miscellaneous Trash",
        "Paper",
        "Plastic",
        "Textile Trash",
        "Vegetation",
    ]

    def test_config_file_exists(self):
        self.assertTrue(CONFIG_FILE.is_file(), f"Config file missing at {CONFIG_FILE}")

    def test_config_content_with_or_without_yaml(self):
        try:
            import yaml
            with open(CONFIG_FILE, "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f)

            self.assertIn("project", cfg)
            self.assertIn("dataset", cfg)
            self.assertIn("models", cfg)
            self.assertIn("optimization", cfg)
            self.assertIn("evaluation", cfg)

            # Check RealWaste classes (strictly 9 classes)
            classes = cfg["dataset"]["classes"]
            self.assertEqual(len(classes), 9)
            self.assertEqual(classes, self.EXPECTED_CLASSES)

            # Check disposal guidance covers all 9 classes
            guidance = cfg["dataset"]["disposal_guidance"]
            for c in self.EXPECTED_CLASSES:
                self.assertIn(c, guidance, f"Missing guidance for class: {c}")
                self.assertIn("bin", guidance[c])
                self.assertIn("action", guidance[c])

        except ImportError:
            # Fallback validation if PyYAML is not yet installed in bare venv
            content = CONFIG_FILE.read_text(encoding="utf-8")
            self.assertIn("project:", content)
            self.assertIn("dataset:", content)
            self.assertIn("models:", content)
            for c in self.EXPECTED_CLASSES:
                self.assertIn(c, content)


if __name__ == "__main__":
    unittest.main()
