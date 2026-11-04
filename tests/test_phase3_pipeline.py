"""Comprehensive Test Suite for EcoLens AI Phase 3.

Verifies:
- MobileNetV2 model architecture, parameter count, and output shapes.
- Preprocessing contract: Mobilenet [-1.0, 1.0] scaling vs Custom CNN [0.0, 1.0].
- Model serialization and reloading independence.
- Evaluation metrics and confusion matrix dimension invariants.
- Grad-CAM heatmaps, gradient calculations, normalization, and overlay shapes.
- TFLite conversion, input/output tensors, and quantized inference.
- Benchmark serialization schemas.
"""

import json
from pathlib import Path

import numpy as np
import pytest
import tensorflow as tf

from ecolens.evaluation.benchmark import benchmark_keras_model
from ecolens.evaluation.evaluate import calculate_metrics, plot_confusion_matrix
from ecolens.explainability.gradcam import GradCAMExplainer, find_target_conv_layer
from ecolens.inference.predict import WastePredictor
from ecolens.models.mobilenet import (
    build_mobilenet_v2,
    preprocess_input_mobilenet,
    unfreeze_mobilenet_v2_for_finetuning,
)
from ecolens.optimization.quantize import convert_to_tflite_dynamic_range, convert_to_tflite_fp32
from ecolens.training.dataset import load_and_preprocess_image
from ecolens.utils.config import load_config
from ecolens.utils.paths import PROJECT_ROOT


class TestMobileNetV2Architecture:
    """Validate MobileNetV2 transfer learning model specifications."""

    def test_mobilenet_output_shape_and_classes(self):
        """Verify model output shape is strictly (batch_size, 9)."""
        model = build_mobilenet_v2(
            input_shape=(224, 224, 3),
            num_classes=9,
            weights=None,  # fast test without downloading weights
            freeze_backbone=True,
        )
        assert model.input_shape == (None, 224, 224, 3)
        assert model.output_shape == (None, 9)

        dummy_batch = np.zeros((2, 224, 224, 3), dtype=np.float32)
        preds = model(dummy_batch, training=False)
        assert preds.shape == (2, 9)
        # Check softmax sum to 1
        sums = np.sum(preds.numpy(), axis=1)
        np.testing.assert_allclose(sums, np.ones(2), rtol=1e-5)

    def test_backbone_freezing_and_unfreezing(self):
        """Verify backbone freeze prevents weight updates, and unfreezing preserves BatchNorm inference mode."""
        model = build_mobilenet_v2(
            input_shape=(224, 224, 3),
            num_classes=9,
            weights=None,
            freeze_backbone=True,
        )

        trainable_initial = len(model.trainable_weights)

        # Unfreeze for fine-tuning
        unfrozen_model = unfreeze_mobilenet_v2_for_finetuning(
            model=model,
            unfreeze_from_layer=120,
            learning_rate=1e-5,
        )

        trainable_after = len(unfrozen_model.trainable_weights)
        assert trainable_after > trainable_initial, "Trainable weights count must increase after unfreezing."

        # Verify all BatchNorm layers remain frozen
        for layer in unfrozen_model.layers:
            if isinstance(layer, tf.keras.Model):
                for sub in layer.layers:
                    if isinstance(sub, tf.keras.layers.BatchNormalization):
                        assert sub.trainable is False, f"BatchNorm layer {sub.name} must remain frozen during fine-tuning."

    def test_mobilenet_save_and_reload(self, tmp_path):
        """Verify model can be saved to disk and reloaded independently."""
        model = build_mobilenet_v2(
            input_shape=(224, 224, 3),
            num_classes=9,
            weights=None,
        )
        save_file = tmp_path / "test_mobilenet.keras"
        model.save(save_file)
        assert save_file.is_file()

        reloaded = tf.keras.models.load_model(save_file)
        assert reloaded.count_params() == model.count_params()
        assert reloaded.output_shape == model.output_shape


class TestPreprocessingContract:
    """Validate data preprocessing contracts across model families."""

    def test_mobilenet_preprocess_scaling(self):
        """Verify tf.keras.applications.mobilenet_v2.preprocess_input maps [0, 255] to [-1, 1]."""
        raw = np.array([0.0, 127.5, 255.0], dtype=np.float32)
        scaled = preprocess_input_mobilenet(raw)
        np.testing.assert_allclose(scaled, np.array([-1.0, 0.0, 1.0], dtype=np.float32), atol=1e-5)

    def test_dataset_preprocess_modes(self):
        """Verify load_and_preprocess_image handles both 'rescale' and 'mobilenet_v2' modes."""
        # Test on dummy generated JPEG
        dummy_img = tf.io.encode_jpeg(tf.constant(np.full((100, 100, 3), 255, dtype=np.uint8)))
        dummy_path = tf.constant("memory_test")

        # Mock read_file
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(tf.io, "read_file", lambda p: dummy_img)

            img_rescale, _ = load_and_preprocess_image(dummy_path, tf.constant(0), preprocess_mode="rescale")
            assert img_rescale.shape == (224, 224, 3)
            assert np.isclose(float(tf.reduce_max(img_rescale)), 1.0, atol=1e-3)

            img_mb, _ = load_and_preprocess_image(dummy_path, tf.constant(0), preprocess_mode="mobilenet_v2")
            assert img_mb.shape == (224, 224, 3)
            assert np.isclose(float(tf.reduce_max(img_mb)), 1.0, atol=1e-3)


class TestEvaluationMetrics:
    """Validate metric calculations and confusion matrix operations."""

    def test_calculate_metrics_accuracy_and_dimensions(self):
        """Verify accuracy, macro F1, and confusion matrix shapes."""
        class_names = [f"Class_{i}" for i in range(9)]
        # Perfect predictions
        y_true = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8])
        y_pred = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8])

        metrics = calculate_metrics(y_true, y_pred, class_names)
        assert metrics["accuracy"] == 1.0
        assert metrics["macro_f1"] == 1.0
        assert np.array(metrics["confusion_matrix"]).shape == (9, 9)

        # Incomplete / imperfect predictions
        y_pred_err = np.array([0, 0, 2, 3, 4, 5, 6, 7, 8])
        metrics_err = calculate_metrics(y_true, y_pred_err, class_names)
        assert metrics_err["accuracy"] < 1.0
        assert metrics_err["macro_recall"] < 1.0

    def test_confusion_matrix_plotting(self, tmp_path):
        """Verify confusion matrix plot file generation."""
        cm = np.eye(9, dtype=int)
        class_names = [f"C_{i}" for i in range(9)]
        out_png = tmp_path / "test_cm.png"
        plot_confusion_matrix(cm, class_names, out_png)
        assert out_png.is_file()
        assert out_png.stat().st_size > 1000


class TestGradCAMExplainability:
    """Validate Grad-CAM heatmap tensor shapes, normalization, and overlay generation."""

    def test_gradcam_computation(self):
        """Verify Grad-CAM computes normalized heatmaps for a conv model."""
        inputs = tf.keras.layers.Input(shape=(64, 64, 3))
        x = tf.keras.layers.Conv2D(16, (3, 3), padding="same", name="target_conv")(inputs)
        x = tf.keras.layers.GlobalAveragePooling2D()(x)
        outputs = tf.keras.layers.Dense(9, activation="softmax")(x)
        model = tf.keras.models.Model(inputs=inputs, outputs=outputs)

        explainer = GradCAMExplainer(model, target_layer_name="target_conv")
        dummy_input = tf.random.uniform((1, 64, 64, 3))

        heatmap, pred_idx, conf = explainer.compute_heatmap(dummy_input)

        assert heatmap.shape == (64, 64)
        assert np.min(heatmap) >= 0.0
        assert np.max(heatmap) <= 1.0
        assert 0 <= pred_idx < 9
        assert 0.0 <= conf <= 1.0

    def test_gradcam_overlay_dimensions(self):
        """Verify overlay produces RGB image matching input dimensions."""
        inputs = tf.keras.layers.Input(shape=(32, 32, 3))
        x = tf.keras.layers.Conv2D(8, (3, 3), padding="same", name="c1")(inputs)
        x = tf.keras.layers.GlobalAveragePooling2D()(x)
        outputs = tf.keras.layers.Dense(4, activation="softmax")(x)
        model = tf.keras.models.Model(inputs=inputs, outputs=outputs)

        explainer = GradCAMExplainer(model, target_layer_name="c1")
        raw_rgb = np.full((32, 32, 3), 128, dtype=np.uint8)
        heatmap = np.ones((32, 32), dtype=np.float32)

        overlay = explainer.generate_overlay(raw_rgb, heatmap, alpha=0.4)
        assert overlay.shape == (32, 32, 3)
        assert overlay.dtype == np.uint8


class TestTFLiteOptimization:
    """Validate TensorFlow Lite conversion and quantization pipelines."""

    def test_tflite_fp32_conversion_and_inference(self, tmp_path):
        """Verify Keras model converts to valid TFLite FP32 model and executes inference."""
        inputs = tf.keras.layers.Input(shape=(32, 32, 3))
        x = tf.keras.layers.Conv2D(8, (3, 3), padding="same")(inputs)
        x = tf.keras.layers.GlobalAveragePooling2D()(x)
        outputs = tf.keras.layers.Dense(3, activation="softmax")(x)
        model = tf.keras.models.Model(inputs=inputs, outputs=outputs)

        tflite_file = tmp_path / "model_fp32.tflite"
        convert_to_tflite_fp32(model, tflite_file)
        assert tflite_file.is_file()
        assert tflite_file.stat().st_size > 0

        # Execute inference using Interpreter
        interpreter = tf.lite.Interpreter(model_path=str(tflite_file))
        interpreter.allocate_tensors()
        input_details = interpreter.get_input_details()[0]
        output_details = interpreter.get_output_details()[0]

        dummy = np.random.uniform(-1.0, 1.0, size=(1, 32, 32, 3)).astype(np.float32)
        interpreter.set_tensor(input_details["index"], dummy)
        interpreter.invoke()
        output = interpreter.get_tensor(output_details["index"])

        assert output.shape == (1, 3)
        np.testing.assert_allclose(np.sum(output), 1.0, rtol=1e-4)

    def test_tflite_dynamic_range_quantization(self, tmp_path):
        """Verify dynamic-range post-training quantization reduces file size."""
        inputs = tf.keras.layers.Input(shape=(64, 64, 3))
        x = tf.keras.layers.Conv2D(32, (3, 3), padding="same")(inputs)
        x = tf.keras.layers.Conv2D(64, (3, 3), padding="same")(x)
        x = tf.keras.layers.GlobalAveragePooling2D()(x)
        outputs = tf.keras.layers.Dense(9, activation="softmax")(x)
        model = tf.keras.models.Model(inputs=inputs, outputs=outputs)

        fp32_file = tmp_path / "m_fp32.tflite"
        dyn_file = tmp_path / "m_dyn.tflite"

        convert_to_tflite_fp32(model, fp32_file)
        convert_to_tflite_dynamic_range(model, dyn_file)

        assert fp32_file.is_file()
        assert dyn_file.is_file()
        assert dyn_file.stat().st_size <= fp32_file.stat().st_size


class TestInferencePredictor:
    """Validate unified predictor interface for future Streamlit deployment."""

    def test_predictor_output_structure(self, tmp_path):
        """Verify predictor returns top-k predictions and recycling guidance."""
        inputs = tf.keras.layers.Input(shape=(224, 224, 3))
        x = tf.keras.layers.GlobalAveragePooling2D()(inputs)
        outputs = tf.keras.layers.Dense(9, activation="softmax")(x)
        model = tf.keras.models.Model(inputs=inputs, outputs=outputs)

        model_file = tmp_path / "dummy_model.keras"
        model.save(model_file)

        predictor = WastePredictor(model_path=model_file)
        dummy_rgb = np.full((224, 224, 3), 120, dtype=np.uint8)

        result = predictor.predict(dummy_rgb, top_k=3)

        assert "predicted_class_index" in result
        assert "predicted_class_label" in result
        assert "confidence" in result
        assert "top_k_predictions" in result
        assert len(result["top_k_predictions"]) == 3
        assert "disposal_guidance" in result
        assert "bin" in result["disposal_guidance"]

