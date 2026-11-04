"""Gradient-weighted Class Activation Mapping (Grad-CAM) for EcoLens AI.

Supports both Custom CNN and MobileNetV2 transfer learning architectures.
Produces spatial attribution heatmaps highlighting discriminative object regions
responsible for class predictions or user-selected candidate categories.

Methodological References:
    Selvaraju et al., "Grad-CAM: Visual Explanations from Deep Networks via
    Gradient-based Localization", ICCV 2017.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import matplotlib.cm as cm
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from PIL import Image

from ecolens.models.mobilenet import preprocess_input_mobilenet
from ecolens.utils.config import load_config
from ecolens.utils.logger import get_logger
from ecolens.utils.paths import PROJECT_ROOT, RESULTS_FIGURES_DIR

logger = get_logger(__name__)


def find_target_conv_layer(model: tf.keras.Model, layer_name: Optional[str] = None) -> tf.keras.layers.Layer:
    """Identify the target 4D convolutional feature layer for Grad-CAM.

    If layer_name is provided, attempts exact match first, then recursive search inside sub-models.
    If None, traverses backwards to locate the last 4D convolutional layer.
    """
    if layer_name:
        # Check top-level layers
        for layer in model.layers:
            if layer.name == layer_name:
                return layer
            # If layer is a sub-model (e.g. mobilenetv2_backbone)
            if isinstance(layer, tf.keras.Model):
                for sub_layer in layer.layers:
                    if sub_layer.name == layer_name:
                        return sub_layer

    # Traverse in reverse for any 4D convolutional layer
    for layer in reversed(model.layers):
        if isinstance(layer, tf.keras.Model):
            for sub_layer in reversed(layer.layers):
                if isinstance(sub_layer, (tf.keras.layers.Conv2D, tf.keras.layers.DepthwiseConv2D)):
                    return sub_layer
                if "conv" in sub_layer.name.lower() or "relu" in sub_layer.name.lower():
                    # Check if output is 4D
                    try:
                        if len(sub_layer.output_shape) == 4:
                            return sub_layer
                    except Exception:
                        pass
        if isinstance(layer, (tf.keras.layers.Conv2D, tf.keras.layers.DepthwiseConv2D)):
            return layer

    raise ValueError(f"Could not automatically locate a convolutional layer in model {model.name}.")


class GradCAMExplainer:
    """Reusable Grad-CAM explainability engine."""

    def __init__(
        self,
        model: tf.keras.Model,
        target_layer_name: Optional[str] = None,
        class_names: Optional[List[str]] = None,
    ):
        self.model = model
        self.class_names = class_names or []
        self.target_layer = find_target_conv_layer(model, target_layer_name)
        self.target_layer_name = self.target_layer.name

        logger.info(
            "GradCAMExplainer initialized for model '%s' targeting conv layer '%s' (output shape: %s).",
            model.name,
            self.target_layer_name,
            getattr(self.target_layer, "output_shape", "unknown"),
        )

        self._build_grad_model()

    def _build_grad_model(self) -> None:
        """Construct multi-output feature extraction model connecting inputs to conv activations & logits."""
        # Detect if model is nested (e.g. contains backbone model)
        nested_backbone = None
        backbone_idx = -1
        for idx, l in enumerate(self.model.layers):
            if isinstance(l, tf.keras.Model):
                nested_backbone = l
                backbone_idx = idx
                break

        if nested_backbone is not None and self.target_layer in nested_backbone.layers:
            # Model with nested backbone
            self.is_nested = True
            self.feature_extractor = tf.keras.models.Model(
                inputs=nested_backbone.inputs,
                outputs=self.target_layer.output,
            )
            head_input = tf.keras.layers.Input(shape=self.target_layer.output_shape[1:])
            x = head_input
            for layer in self.model.layers[backbone_idx + 1:]:
                x = layer(x)
            self.head_model = tf.keras.models.Model(inputs=head_input, outputs=x)
            self.grad_model = None
        else:
            self.is_nested = False
            self.grad_model = tf.keras.models.Model(
                inputs=[self.model.inputs],
                outputs=[self.target_layer.output, self.model.output],
            )

    def compute_heatmap(
        self,
        image_tensor: tf.Tensor,
        class_idx: Optional[int] = None,
        eps: float = 1e-8,
    ) -> Tuple[np.ndarray, int, float]:
        """Compute 2D normalized Grad-CAM heatmap for a single image tensor.

        Args:
            image_tensor: 4D tensor of shape (1, H, W, 3) preprocessed for the model.
            class_idx: Categorical class index to explain. If None, uses top predicted class.
            eps: Epsilon to prevent division by zero during normalization.

        Returns:
            Tuple of (heatmap_2d [H, W] normalized in [0, 1], predicted_class_idx, confidence_score).
        """
        if len(image_tensor.shape) != 4 or image_tensor.shape[0] != 1:
            raise ValueError(f"image_tensor must have shape (1, H, W, 3); got {image_tensor.shape}")

        with tf.GradientTape() as tape:
            if getattr(self, "is_nested", False):
                conv_outputs = self.feature_extractor(image_tensor, training=False)
                tape.watch(conv_outputs)
                predictions = self.head_model(conv_outputs, training=False)
            else:
                conv_outputs, predictions = self.grad_model(image_tensor, training=False)

            if class_idx is None:
                class_idx = int(tf.argmax(predictions[0]))

            confidence = float(predictions[0][class_idx])
            loss = predictions[:, class_idx]

        # Extract gradients of class score w.r.t. conv feature maps
        grads = tape.gradient(loss, conv_outputs)
        if grads is None:
            logger.warning("Gradients are None; returning uniform heatmap.")
            return np.zeros((image_tensor.shape[1], image_tensor.shape[2]), dtype=np.float32), class_idx, confidence

        # Channel importance weights: Global Average Pooling of gradients
        # alpha_k^c = (1 / Z) * sum_i sum_j (d y^c / d A_ij^k)
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

        # Weighted combination of feature maps
        conv_outputs = conv_outputs[0]
        heatmap = tf.reduce_sum(tf.multiply(pooled_grads, conv_outputs), axis=-1)

        # Apply ReLU: only positive contributions toward target class are retained
        heatmap = tf.maximum(heatmap, 0.0)

        # Normalize heatmap safely between [0.0, 1.0]
        max_val = tf.math.reduce_max(heatmap)
        if max_val > 0:
            heatmap = heatmap / (max_val + eps)
        else:
            heatmap = tf.zeros_like(heatmap)

        heatmap_np = heatmap.numpy()
        return heatmap_np, class_idx, confidence

    # Alias for API ergonomics
    generate_heatmap = compute_heatmap

    def generate_overlay(
        self,
        original_image_rgb: np.ndarray,
        heatmap_2d: np.ndarray,
        alpha: float = 0.4,
        colormap_name: str = "jet",
    ) -> np.ndarray:
        """Resize heatmap to original resolution and overlay on RGB image."""
        h, w = original_image_rgb.shape[:2]

        # Resize heatmap using bilinear interpolation
        heatmap_resized = tf.image.resize(
            heatmap_2d[..., np.newaxis], (h, w), method="bilinear"
        ).numpy().squeeze()

        # Rescale heatmap to [0, 255]
        heatmap_uint8 = np.uint8(255 * heatmap_resized)

        # Apply colormap
        if hasattr(plt, "colormaps"):
            colormap = plt.colormaps.get_cmap(colormap_name)
        else:
            colormap = cm.get_cmap(colormap_name)
        colored_heatmap = colormap(heatmap_resized)[:, :, :3]  # Drop alpha channel
        colored_heatmap = np.uint8(255 * colored_heatmap)

        # Normalize original image to [0, 255] uint8 if float
        if original_image_rgb.dtype != np.uint8:
            if np.max(original_image_rgb) <= 1.0:
                base_img = np.uint8(255 * original_image_rgb)
            else:
                base_img = np.uint8(original_image_rgb)
        else:
            base_img = original_image_rgb.copy()

        # Superimpose
        overlay = np.uint8(base_img * (1.0 - alpha) + colored_heatmap * alpha)
        return overlay

    def explain_and_visualize(
        self,
        image_path: Union[str, Path],
        target_size: Tuple[int, int] = (224, 224),
        preprocess_mode: str = "mobilenet_v2",
        class_idx: Optional[int] = None,
        true_label: Optional[str] = None,
        output_path: Optional[Path] = None,
        alpha: float = 0.4,
    ) -> Dict[str, Any]:
        """Generate full end-to-end explanation figure for an input image file."""
        img_p = Path(image_path)
        if not img_p.is_file():
            raise FileNotFoundError(f"Image not found at {img_p}")

        # Load raw image
        raw_pil = Image.open(img_p).convert("RGB")
        raw_resized = raw_pil.resize(target_size, Image.Resampling.BILINEAR)
        raw_rgb = np.array(raw_resized)

        # Preprocess tensor according to model specification
        img_array = raw_rgb.astype(np.float32)
        if preprocess_mode == "mobilenet_v2":
            img_tensor = tf.keras.applications.mobilenet_v2.preprocess_input(img_array)
        elif preprocess_mode == "rescale":
            img_tensor = img_array / 255.0
        else:
            img_tensor = img_array

        input_batch = np.expand_dims(img_tensor, axis=0)

        # Compute Grad-CAM
        heatmap, pred_idx, conf = self.compute_heatmap(input_batch, class_idx=class_idx)
        overlay = self.generate_overlay(raw_rgb, heatmap, alpha=alpha)

        pred_name = self.class_names[pred_idx] if self.class_names and pred_idx < len(self.class_names) else f"Class {pred_idx}"
        target_name = pred_name if class_idx is None else (self.class_names[class_idx] if self.class_names else f"Class {class_idx}")

        # Render 3-panel explanation
        fig, axes = plt.subplots(1, 3, figsize=(15, 5), dpi=300)

        # Panel 1: Original Image
        axes[0].imshow(raw_rgb)
        title_1 = f"Original Input\nFile: {img_p.name}"
        if true_label:
            title_1 += f"\nTrue Label: {true_label}"
        axes[0].set_title(title_1, fontsize=10, fontweight="bold")
        axes[0].axis("off")

        # Panel 2: Grad-CAM Heatmap
        im2 = axes[1].imshow(heatmap, cmap="jet")
        axes[1].set_title(f"Grad-CAM Heatmap\nTarget Conv: {self.target_layer_name}", fontsize=10, fontweight="bold")
        axes[1].axis("off")
        plt.colorbar(im2, ax=axes[1], fraction=0.046, pad=0.04)

        # Panel 3: Alpha Blended Overlay
        axes[2].imshow(overlay)
        axes[2].set_title(
            f"Explanation Overlay\nExplained: {target_name} ({conf * 100:.1f}% conf)",
            fontsize=10,
            fontweight="bold",
        )
        axes[2].axis("off")

        plt.suptitle(
            f"EcoLens Grad-CAM Attribution — {self.model.name}\n"
            f"Prediction: {pred_name} (Confidence: {conf:.4f})",
            fontsize=12,
            fontweight="bold",
            y=0.98,
        )
        plt.tight_layout()

        if output_path:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(output_path, dpi=300)
            logger.info("Saved Grad-CAM explanation figure to: %s", output_path)

        plt.close(fig)

        return {
            "image_path": str(img_p),
            "target_layer": self.target_layer_name,
            "predicted_class_idx": int(pred_idx),
            "predicted_class_name": pred_name,
            "confidence": round(conf, 4),
            "explained_class_idx": int(class_idx) if class_idx is not None else int(pred_idx),
            "explained_class_name": target_name,
            "true_label": true_label,
            "heatmap_min": float(np.min(heatmap)),
            "heatmap_max": float(np.max(heatmap)),
            "heatmap_mean": float(np.mean(heatmap)),
        }


def run_gradcam_suite(
    model: tf.keras.Model,
    manifest_path: Path,
    output_dir: Path,
    target_layer_name: Optional[str] = None,
    preprocess_mode: str = "mobilenet_v2",
    target_size: Tuple[int, int] = (224, 224),
    samples_per_class: int = 1,
) -> List[Dict[str, Any]]:
    """Generate Grad-CAM explanations for samples from the test manifest."""
    import pandas as pd

    df = pd.read_csv(manifest_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    config = load_config()
    classes = config.get("dataset", {}).get("classes", []) or config.get("classes", [])

    explainer = GradCAMExplainer(model=model, target_layer_name=target_layer_name, class_names=classes)

    # Pick samples covering each class
    selected_records = []
    for cls in df["class_label"].unique():
        cls_df = df[df["class_label"] == cls]
        sampled = cls_df.head(samples_per_class)
        for _, row in sampled.iterrows():
            selected_records.append(row)

    results = []
    for idx, row in enumerate(selected_records):
        img_rel = row["filepath"]
        img_path = PROJECT_ROOT / img_rel
        if not img_path.is_file():
            # Check relative to manifest parent or data root
            alt_path = PROJECT_ROOT / "data" / "raw" / "realwaste" / "realwaste-main" / "RealWaste" / row["class_label"] / row["filename"]
            if alt_path.is_file():
                img_path = alt_path
            else:
                logger.warning("Image %s not found; skipping", img_rel)
                continue

        true_label = row["class_label"]
        safe_name = f"gradcam_{model.name}_{true_label}_{row['filename']}.png"
        out_file = output_dir / safe_name

        try:
            res = explainer.explain_and_visualize(
                image_path=img_path,
                target_size=target_size,
                preprocess_mode=preprocess_mode,
                true_label=true_label,
                output_path=out_file,
            )
            results.append(res)
        except Exception as e:
            logger.error("Error generating Grad-CAM for %s: %s", img_path, e)

    logger.info("Generated %d Grad-CAM visualizations in %s", len(results), output_dir)
    return results


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Generate Grad-CAM visual explanations.")
    parser.add_argument("--model-path", type=str, default="artifacts/models/mobilenetv2_best.keras")
    parser.add_argument("--manifest-path", type=str, default="data/manifests/test_manifest.csv")
    parser.add_argument("--output-dir", type=str, default="results/figures/gradcam")
    parser.add_argument("--target-layer", type=str, default=None)
    parser.add_argument("--preprocess-mode", type=str, default="mobilenet_v2")
    args = parser.parse_args()

    model_p = PROJECT_ROOT / args.model_path
    manifest_p = PROJECT_ROOT / args.manifest_path
    out_dir = PROJECT_ROOT / args.output_dir

    logger.info("Loading model from %s...", model_p)
    model = tf.keras.models.load_model(model_p)

    out_records = run_gradcam_suite(
        model=model,
        manifest_path=manifest_p,
        output_dir=out_dir,
        target_layer_name=args.target_layer,
        preprocess_mode=args.preprocess_mode,
    )

    summary_file = out_dir / f"gradcam_summary_{model.name}.json"
    with open(summary_file, "w") as f:
        json.dump(out_records, f, indent=2)
    logger.info("Saved Grad-CAM summary to %s", summary_file)
