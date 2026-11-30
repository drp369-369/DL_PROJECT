"""Unified Inference Pipeline for EcoLens AI.

Provides modular single-image and batch classification interfaces for both
TensorFlow Keras and TensorFlow Lite models, mapping predictions to the
canonical 9-class RealWaste taxonomy and returning recycling / disposal guidance.

Designed for direct integration with the future Streamlit web app (Phase 4).
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from PIL import Image
import tensorflow as tf

from ecolens.models.mobilenet import preprocess_input_mobilenet
from ecolens.utils.config import load_config
from ecolens.utils.logger import get_logger
from ecolens.utils.paths import ARTIFACTS_MODELS_DIR, PROJECT_ROOT

logger = get_logger(__name__)


class WastePredictor:
    """Unified inference engine for EcoLens models."""

    def __init__(
        self,
        model_path: Optional[Union[str, Path]] = None,
        config: Optional[Dict[str, Any]] = None,
        target_size: Tuple[int, int] = (224, 224),
    ):
        self.config = config or load_config()
        self.target_size = target_size
        self.classes: List[str] = self.config.get("dataset", {}).get(
            "classes",
            [
                "Cardboard",
                "Food Organics",
                "Glass",
                "Metal",
                "Miscellaneous Trash",
                "Paper",
                "Plastic",
                "Textile Trash",
                "Vegetation",
            ],
        )
        self.disposal_guidance: Dict[str, Dict[str, Any]] = self.config.get(
            "dataset", {}
        ).get("disposal_guidance", {})

        # Default model selection
        if model_path is None:
            default_keras = ARTIFACTS_MODELS_DIR / "mobilenetv2_best.keras"
            default_tflite = ARTIFACTS_MODELS_DIR / "mobilenetv2_dynamic_range.tflite"
            if default_keras.is_file():
                self.model_path = default_keras
            elif default_tflite.is_file():
                self.model_path = default_tflite
            else:
                self.model_path = ARTIFACTS_MODELS_DIR / "custom_cnn_best.keras"
        else:
            self.model_path = Path(model_path)

        self.is_tflite = self.model_path.suffix.lower() == ".tflite"
        self._load_model()

    def _load_model(self) -> None:
        """Initialize Keras model or TFLite Interpreter."""
        if not self.model_path.is_file():
            raise FileNotFoundError(f"Model file not found at: {self.model_path}")

        if self.is_tflite:
            logger.info("Initializing TFLite Interpreter from %s...", self.model_path.name)
            self.interpreter = tf.lite.Interpreter(model_path=str(self.model_path))
            self.interpreter.allocate_tensors()
            self.input_details = self.interpreter.get_input_details()[0]
            self.output_details = self.interpreter.get_output_details()[0]
            self.keras_model = None
        else:
            logger.info("Loading Keras model from %s...", self.model_path.name)
            try:
                self.keras_model = tf.keras.models.load_model(self.model_path, compile=False)
                self.interpreter = None
            except Exception as ex:
                fallback_fp16 = self.model_path.parent / "model_fp16.tflite"
                if fallback_fp16.is_file():
                    logger.warning(
                        "Keras load failed (%s); falling back to TFLite Float16 (%s).",
                        ex,
                        fallback_fp16.name,
                    )
                    self.model_path = fallback_fp16
                    self.is_tflite = True
                    self.interpreter = tf.lite.Interpreter(model_path=str(fallback_fp16))
                    self.interpreter.allocate_tensors()
                    self.input_details = self.interpreter.get_input_details()[0]
                    self.output_details = self.interpreter.get_output_details()[0]
                    self.keras_model = None
                else:
                    raise

    def preprocess_image(
        self,
        image_input: Union[str, Path, Image.Image, np.ndarray],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Load, resize, and preprocess image input.

        Returns:
            Tuple of (raw_rgb_uint8 [H, W, 3], preprocessed_tensor_batch [1, H, W, 3]).
        """
        if isinstance(image_input, (str, Path)):
            pil_img = Image.open(image_input).convert("RGB")
        elif isinstance(image_input, np.ndarray):
            pil_img = Image.fromarray(image_input).convert("RGB")
        elif isinstance(image_input, Image.Image):
            pil_img = image_input.convert("RGB")
        else:
            raise TypeError(f"Unsupported image type: {type(image_input)}")

        resized_pil = pil_img.resize(self.target_size, Image.Resampling.BILINEAR)
        raw_rgb = np.array(resized_pil, dtype=np.uint8)

        # Detect model preprocessing requirements
        is_custom_cnn = "custom_cnn" in self.model_path.name.lower()

        img_float = raw_rgb.astype(np.float32)
        if is_custom_cnn:
            # Scaled to [0.0, 1.0]
            norm_tensor = img_float / 255.0
        else:
            # MobileNetV2 scaled to [-1.0, 1.0]
            norm_tensor = tf.keras.applications.mobilenet_v2.preprocess_input(img_float)

        batch = np.expand_dims(norm_tensor, axis=0)
        return raw_rgb, batch

    def predict(
        self,
        image_input: Union[str, Path, Image.Image, np.ndarray],
        top_k: int = 3,
    ) -> Dict[str, Any]:
        """Perform classification inference on a single image.

        Args:
            image_input: Filepath, PIL Image, or numpy array.
            top_k: Number of highest ranking predictions to return.

        Returns:
            Dictionary containing prediction results, probabilities, and disposal instructions.
        """
        raw_rgb, input_batch = self.preprocess_image(image_input)

        if self.is_tflite:
            input_dtype = self.input_details["dtype"]
            inp = input_batch
            if input_dtype in (np.uint8, np.int8):
                scale, zero_point = self.input_details.get("quantization", (1.0, 0))
                inp = np.round(inp / scale + zero_point).astype(input_dtype)

            self.interpreter.set_tensor(self.input_details["index"], inp)
            self.interpreter.invoke()
            raw_output = self.interpreter.get_tensor(self.output_details["index"])[0]
        else:
            raw_output = self.keras_model(input_batch, training=False).numpy()[0]

        # Convert logits to probabilities if necessary
        if np.min(raw_output) < 0.0 or np.sum(raw_output) < 0.98 or np.sum(raw_output) > 1.02:
            exp_scores = np.exp(raw_output - np.max(raw_output))
            probs = exp_scores / np.sum(exp_scores)
        else:
            probs = raw_output

        pred_idx = int(np.argmax(probs))
        confidence = float(probs[pred_idx])
        pred_label = self.classes[pred_idx] if pred_idx < len(self.classes) else f"Class_{pred_idx}"

        # Top-K candidate predictions
        top_indices = np.argsort(probs)[::-1][:top_k]
        top_k_list = [
            {
                "rank": rank + 1,
                "class_index": int(i),
                "class_label": self.classes[i] if i < len(self.classes) else f"Class_{i}",
                "confidence": round(float(probs[i]), 4),
                "percentage": f"{probs[i] * 100:.1f}%",
            }
            for rank, i in enumerate(top_indices)
        ]

        # Retrieve recycling guidance
        guidance = self.disposal_guidance.get(
            pred_label,
            {
                "bin": "General Sorting / Municipal Facility",
                "action": "Check local municipal recycling guidelines.",
                "recyclable": False,
            },
        )

        return {
            "predicted_class_index": pred_idx,
            "predicted_class_label": pred_label,
            "confidence": round(confidence, 4),
            "confidence_percentage": f"{confidence * 100:.1f}%",
            "top_k_predictions": top_k_list,
            "all_probabilities": {self.classes[i]: round(float(probs[i]), 4) for i in range(len(self.classes))},
            "disposal_guidance": guidance,
            "model_used": self.model_path.name,
            "is_edge_optimized": self.is_tflite,
        }

