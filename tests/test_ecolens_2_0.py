"""Unit & Integration Tests for EcoLens AI 2.0 Enhancements (Stage I).

Covers:
- Validation-only Temperature Scaling, NLL, Brier score, and ECE.
- Spatial Kernel-SHAP attribution output shapes and finite values.
- Regional recycling guidance (India, Australia, USA, EU) and thresholds.
- Full-Integer INT8 TFLite tensor verification & inference (when artifact exists).
- Syllabus coverage documentation.
"""

from pathlib import Path

import numpy as np
import pytest
import tensorflow as tf

from ecolens.app.recommendations import SUPPORTED_REGIONS, get_recommendation
from ecolens.evaluation.calibration import (
    analyze_confidence_thresholds,
    compute_brier_score,
    compute_ece,
    compute_nll,
    fit_temperature,
    softmax_with_temperature,
)
from ecolens.explainability.shap_demo import compute_spatial_shap
from ecolens.utils.paths import ARTIFACTS_DIR, PROJECT_ROOT


def test_calibration_metrics_and_temperature_fit():
    """Verify Temperature Scaling reduces overconfident NLL and computes valid ECE/Brier."""
    rng = np.random.default_rng(42)
    labels = rng.integers(0, 9, size=100)
    logits = rng.normal(0, 1, size=(100, 9))
    # Inject overconfident signal
    for i, y in enumerate(labels):
        logits[i, y] += 4.0
    logits *= 3.0

    probs_uncal = softmax_with_temperature(logits, 1.0)
    t_opt = fit_temperature(logits, labels)
    probs_cal = softmax_with_temperature(logits, t_opt)

    assert 0.1 <= t_opt <= 10.0
    nll_uncal = compute_nll(probs_uncal, labels)
    nll_cal = compute_nll(probs_cal, labels)
    assert nll_cal <= nll_uncal + 1e-4

    brier = compute_brier_score(probs_cal, labels)
    ece, bins = compute_ece(probs_cal, labels, n_bins=10)
    assert 0.0 <= brier <= 2.0
    assert 0.0 <= ece <= 1.0
    assert len(bins) == 10

    thr_rows = analyze_confidence_thresholds(probs_cal, labels, thresholds=(0.5, 0.7))
    assert len(thr_rows) == 2
    assert thr_rows[0]["accepted_count"] + thr_rows[0]["warned_count"] == 100


def test_spatial_shap_shapes_and_finiteness():
    """Verify Spatial Kernel-SHAP returns expected 4x4 grid and (H, W) map."""
    dummy_img = np.random.randint(0, 255, size=(64, 64, 3), dtype=np.uint8)

    def _mock_probs(batch: np.ndarray) -> np.ndarray:
        # Deterministic score proportional to red channel mean
        scores = np.mean(batch[:, :, :, 0], axis=(1, 2)) / 255.0
        probs = np.full((len(batch), 9), 0.05, dtype=np.float32)
        probs[:, 0] = scores
        probs /= np.sum(probs, axis=1, keepdims=True)
        return probs

    res = compute_spatial_shap(dummy_img, _mock_probs, target_class_idx=0, grid_size=4, num_samples=24)
    assert res["shap_grid"].shape == (4, 4)
    assert res["shap_map"].shape == (64, 64)
    assert np.all(np.isfinite(res["shap_map"]))


def test_regional_recommendations_and_threshold():
    """Verify all 4 regions return structured guidance, disclaimers, and threshold alerts."""
    for reg in SUPPORTED_REGIONS:
        rec = get_recommendation("Cardboard", confidence=0.55, region=reg, confidence_threshold=0.60)
        assert rec["region"] == reg
        assert rec["is_low_confidence"] is True
        assert "low_confidence_warning" in rec
        assert "regional_overview" in rec and len(rec["regional_overview"]) > 20
        assert "regional_reference" in rec and len(rec["regional_reference"]) > 5

    india_food = get_recommendation("Food Organics", confidence=0.90, region="India", confidence_threshold=0.60)
    assert india_food["is_low_confidence"] is False
    assert "Wet Waste" in india_food["regional_stream"]


def test_full_int8_tflite_inference_if_present():
    """Verify Full-Integer INT8 TFLite model has int8 I/O tensors and executes cleanly."""
    full_int8_path = ARTIFACTS_DIR / "experiments" / "exp_mobilenet_extended" / "model_full_int8.tflite"
    if not full_int8_path.is_file():
        pytest.skip("Full-Integer INT8 artifact not generated yet.")

    interpreter = tf.lite.Interpreter(model_path=str(full_int8_path))
    interpreter.allocate_tensors()
    in_det = interpreter.get_input_details()[0]
    out_det = interpreter.get_output_details()[0]
    assert in_det["dtype"] == np.int8
    assert out_det["dtype"] == np.int8

    dummy_in = np.zeros(tuple(in_det["shape"]), dtype=np.int8)
    interpreter.set_tensor(in_det["index"], dummy_in)
    interpreter.invoke()
    out = interpreter.get_tensor(out_det["index"])
    assert out.shape == (1, 9)


def test_syllabus_doc_present():
    """Verify CS3202 syllabus coverage document exists."""
    assert (PROJECT_ROOT / "docs" / "optimization" / "syllabus_coverage.md").is_file()
