"""Unit and Integration Tests for EcoLens AI Phase 4 (Streamlit & App Modules).

Validates:
1. Recycling recommendation knowledge base and fallback routines.
2. Image input validation rules (size, format, corruption, dimensions).
3. End-to-end inference integration via WastePredictor.
4. Grad-CAM attribution generation and visualization helpers.
"""

import io
from pathlib import Path
import unittest

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from ecolens.app.components import (
    MAX_UPLOAD_SIZE_BYTES,
    validate_uploaded_image,
)
from ecolens.app.recommendations import (
    CANONICAL_CLASSES,
    DEFAULT_DISCLAIMER,
    RECYCLING_KNOWLEDGE_BASE,
    get_recommendation,
)
from ecolens.app.visualization import (
    plot_all_class_probabilities,
    plot_confusion_matrix_seaborn,
    plot_gradcam_triptych,
    plot_top_k_horizontal,
)
from ecolens.explainability.gradcam import GradCAMExplainer
from ecolens.inference.predict import WastePredictor
from ecolens.utils.paths import ARTIFACTS_MODELS_DIR


class MockUploadedFile:
    """Mock Streamlit UploadedFile object for unit testing."""

    def __init__(self, name: str, data: bytes):
        self.name = name
        self._data = data
        self.size = len(data)

    def getvalue(self) -> bytes:
        return self._data


class TestRecyclingRecommendations(unittest.TestCase):
    """Test suite for intelligent recycling assistant recommendations."""

    def test_canonical_classes_coverage(self):
        """Ensure all 9 canonical classes exist in knowledge base with valid schema."""
        self.assertEqual(len(CANONICAL_CLASSES), 9)
        required_keys = {
            "bin",
            "recyclable",
            "category",
            "description",
            "preparation_steps",
            "contamination_warnings",
            "environmental_impact",
            "symbol",
        }
        for cls in CANONICAL_CLASSES:
            self.assertIn(cls, RECYCLING_KNOWLEDGE_BASE)
            record = RECYCLING_KNOWLEDGE_BASE[cls]
            for key in required_keys:
                self.assertIn(key, record, f"Missing key '{key}' in class '{cls}'")
            self.assertIsInstance(record["preparation_steps"], list)
            self.assertGreater(len(record["preparation_steps"]), 0)
            self.assertIsInstance(record["contamination_warnings"], list)
            self.assertGreater(len(record["contamination_warnings"]), 0)

    def test_case_insensitivity_and_whitespace(self):
        """Verify recommendation lookup handles varying casing and whitespace."""
        res_lower = get_recommendation("plastic")
        res_upper = get_recommendation("  PLASTIC  ")
        res_exact = get_recommendation("Plastic")

        self.assertEqual(res_lower["class_label"], "Plastic")
        self.assertEqual(res_upper["class_label"], "Plastic")
        self.assertEqual(res_exact["bin"], res_lower["bin"])

    def test_low_confidence_caveat(self):
        """Verify low-confidence flag and message are attached when confidence < 0.50."""
        high_conf = get_recommendation("Metal", confidence=0.88)
        self.assertFalse(high_conf["is_low_confidence"])
        self.assertNotIn("low_confidence_warning", high_conf)

        low_conf = get_recommendation("Metal", confidence=0.35)
        self.assertTrue(low_conf["is_low_confidence"])
        self.assertIn("low_confidence_warning", low_conf)
        self.assertIn("35.0%", low_conf["low_confidence_warning"])

    def test_food_organics_limitation_notice(self):
        """Verify Food Organics recommendation attaches known recall deficit notice."""
        rec = get_recommendation("Food Organics", confidence=0.75)
        self.assertIn("model_limitation_notice", rec)
        self.assertIn("3.28%", rec["model_limitation_notice"])

    def test_unknown_class_fallback(self):
        """Verify graceful fallback for out-of-distribution or unknown labels."""
        rec = get_recommendation("Industrial Biohazard")
        self.assertEqual(rec["class_label"], "Industrial Biohazard")
        self.assertFalse(rec["recyclable"])
        self.assertIn("General Residual", rec["bin"])
        self.assertIn("disclaimer", rec)


class TestImageValidation(unittest.TestCase):
    """Test suite for image upload validation."""

    def test_none_file(self):
        valid, img, msg = validate_uploaded_image(None)
        self.assertFalse(valid)
        self.assertIsNone(img)
        self.assertIn("No file uploaded", msg)

    def test_invalid_extension(self):
        f = MockUploadedFile("script.py", b"print('hello')")
        valid, img, msg = validate_uploaded_image(f)
        self.assertFalse(valid)
        self.assertIn("Unsupported file format", msg)

    def test_empty_file(self):
        f = MockUploadedFile("empty.jpg", b"")
        valid, img, msg = validate_uploaded_image(f)
        self.assertFalse(valid)
        self.assertIn("empty", msg.lower())

    def test_corrupt_image_bytes(self):
        f = MockUploadedFile("broken.png", b"NOT_A_VALID_IMAGE_HEADER_123456789")
        valid, img, msg = validate_uploaded_image(f)
        self.assertFalse(valid)
        self.assertIn("Corrupt or unreadable", msg)

    def test_valid_jpeg(self):
        # Generate valid in-memory JPEG
        pil_img = Image.new("RGB", (120, 120), color=(50, 150, 200))
        buf = io.BytesIO()
        pil_img.save(buf, format="JPEG")
        raw_bytes = buf.getvalue()

        f = MockUploadedFile("sample.jpg", raw_bytes)
        valid, out_img, msg = validate_uploaded_image(f)
        self.assertTrue(valid)
        self.assertIsNone(msg)
        self.assertIsNotNone(out_img)
        self.assertEqual(out_img.size, (120, 120))


class TestInferenceAndVisualization(unittest.TestCase):
    """Test suite for inference integration and visualization figures."""

    @classmethod
    def setUpClass(cls):
        # Locate available model
        cls.mobilenet_keras = ARTIFACTS_MODELS_DIR / "mobilenetv2_best.keras"
        cls.predictor = WastePredictor(model_path=cls.mobilenet_keras)

    def test_waste_predictor_synthetic_inference(self):
        """Run inference on synthetic RGB array and verify response contract."""
        test_img = np.random.randint(0, 256, (224, 224, 3), dtype=np.uint8)
        res = self.predictor.predict(test_img, top_k=3)

        self.assertIn("predicted_class_index", res)
        self.assertIn("predicted_class_label", res)
        self.assertIn("confidence", res)
        self.assertIn("top_k_predictions", res)
        self.assertIn("all_probabilities", res)

        # Probabilities sum to 1.0 within tolerance
        probs_sum = sum(res["all_probabilities"].values())
        self.assertAlmostEqual(probs_sum, 1.0, places=2)

        # Top-k ordering
        top_k = res["top_k_predictions"]
        self.assertEqual(len(top_k), 3)
        self.assertGreaterEqual(top_k[0]["confidence"], top_k[1]["confidence"])
        self.assertGreaterEqual(top_k[1]["confidence"], top_k[2]["confidence"])

    def test_gradcam_explainer_execution(self):
        """Verify Grad-CAM produces bounded 2D heatmap."""
        explainer = GradCAMExplainer(model=self.predictor.keras_model, class_names=self.predictor.classes)
        test_img = np.random.randint(0, 256, (224, 224, 3), dtype=np.uint8)
        raw_rgb, input_tensor = self.predictor.preprocess_image(test_img)

        heatmap, pred_idx, conf = explainer.generate_heatmap(input_tensor, class_idx=0)
        self.assertEqual(len(heatmap.shape), 2)
        self.assertGreaterEqual(float(np.min(heatmap)), 0.0)
        self.assertLessEqual(float(np.max(heatmap)), 1.0 + 1e-4)

        overlay = explainer.generate_overlay(raw_rgb, heatmap, alpha=0.4)
        self.assertEqual(overlay.shape, (224, 224, 3))
        self.assertEqual(overlay.dtype, np.uint8)

    def test_plotting_helpers(self):
        """Verify plotting helpers generate valid Matplotlib figures without errors."""
        top_k_data = [
            {"rank": 1, "class_label": "Plastic", "confidence": 0.65},
            {"rank": 2, "class_label": "Glass", "confidence": 0.20},
            {"rank": 3, "class_label": "Metal", "confidence": 0.15},
        ]
        fig1 = plot_top_k_horizontal(top_k_data)
        self.assertIsInstance(fig1, plt.Figure)
        plt.close(fig1)

        all_probs = {cls: 0.11 for cls in CANONICAL_CLASSES}
        fig2 = plot_all_class_probabilities(all_probs, "Plastic")
        self.assertIsInstance(fig2, plt.Figure)
        plt.close(fig2)

        cm = np.zeros((9, 9), dtype=int)
        fig3 = plot_confusion_matrix_seaborn(cm.tolist(), CANONICAL_CLASSES)
        self.assertIsInstance(fig3, plt.Figure)
        plt.close(fig3)


if __name__ == "__main__":
    unittest.main()

