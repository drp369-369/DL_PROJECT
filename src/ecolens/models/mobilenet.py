"""MobileNetV2 Transfer Learning Architecture for EcoLens AI.

Implements a feature-extractor and fine-tuning pipeline utilizing MobileNetV2
pre-trained on ImageNet, coupled with a custom classification head designed
specifically for the 9-class RealWaste taxonomy.
"""

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, regularizers

from ecolens.utils.logger import get_logger
from ecolens.utils.paths import PROJECT_ROOT

logger = get_logger(__name__)

# Ensure Keras cache points to local project repository to avoid sandbox permission errors
_local_keras = PROJECT_ROOT / ".keras"
if _local_keras.is_dir() and "USERPROFILE" not in os.environ:
    os.environ["USERPROFILE"] = str(PROJECT_ROOT)


def preprocess_input_mobilenet(
    images: Union[tf.Tensor, np.ndarray],
) -> Union[tf.Tensor, np.ndarray]:
    """Apply standard MobileNetV2 preprocessing to RGB image tensors.

    Scales pixel values from native range [0.0, 255.0] to [-1.0, 1.0].
    Strictly wraps tf.keras.applications.mobilenet_v2.preprocess_input.

    Args:
        images: Image tensor or numpy array of float32 values in [0, 255].

    Returns:
        Preprocessed image tensor scaled to [-1.0, 1.0].
    """
    return tf.keras.applications.mobilenet_v2.preprocess_input(images)


def build_mobilenet_v2(
    input_shape: Tuple[int, int, int] = (224, 224, 3),
    num_classes: int = 9,
    weights: Optional[str] = "imagenet",
    freeze_backbone: bool = True,
    dense_units: Tuple[int, ...] = (256,),
    dropout_rate: float = 0.3,
    use_batch_norm: bool = True,
    l2_reg: float = 1e-4,
    output_activation: Optional[str] = "softmax",
    model_name: str = "EcoLens_MobileNetV2",
) -> tf.keras.Model:
    """Build and return a transfer learning model based on MobileNetV2.

    Architectural Rationale:
    1. Backbone: MobileNetV2 with inverted residual blocks and linear bottlenecks.
       Provides high representational power (ImageNet features) with low parameter
       footprint (~2.2M backbone weights), ideal for low-latency edge deployment.
    2. Frozen vs Trainable: During Stage A, backbone weights are frozen to allow the
       randomly initialized classification head to converge without destroying
       pre-trained feature extractors.
    3. Global Average Pooling (GAP): Condenses the 7x7x1280 feature maps into a 1280-dim
       vector, discarding spatial dimensions while preserving activation magnitude.
    4. Regularized Head: Dense projection layer (default 256 units) with Batch Normalization
       and Dropout (0.3) prevents overfitting on RealWaste's 3,327 training samples.
    5. Output Convention: Produces 9-class probabilities via Softmax (or raw logits
       if output_activation is None), matching the custom CNN baseline contract.

    Args:
        input_shape: Input image dimensions (H, W, C). Default (224, 224, 3).
        num_classes: Number of target categories (9 for RealWaste).
        weights: "imagenet" for pre-trained weights, or None for random initialization.
        freeze_backbone: Whether to freeze backbone weights initially (Stage A).
        dense_units: Hidden units for dense projection layers before classification.
        dropout_rate: Dropout rate for regularization.
        use_batch_norm: Whether to apply BatchNormalization in head.
        l2_reg: L2 regularization penalty for dense layers.
        output_activation: "softmax" for probabilities, or None for logits.
        model_name: Name of the resulting Keras model.

    Returns:
        tf.keras.Model instance.
    """
    # Ensure keras finds cached weights if running in sandboxed environment
    if "USERPROFILE" not in os.environ and (PROJECT_ROOT / ".keras").is_dir():
        os.environ["USERPROFILE"] = str(PROJECT_ROOT)

    inputs = layers.Input(shape=input_shape, name="input_image")

    # Resolve pretrained weights cleanly, prioritizing local cached weights
    resolved_weights = weights
    if weights == "imagenet":
        local_weights = PROJECT_ROOT / ".keras" / "models" / "mobilenet_v2_weights_tf_dim_ordering_tf_kernels_1.0_224_no_top.h5"
        alt_weights = PROJECT_ROOT / "artifacts" / ".keras" / "models" / "mobilenet_v2_weights_tf_dim_ordering_tf_kernels_1.0_224_no_top.h5"
        if local_weights.is_file():
            resolved_weights = str(local_weights)
        elif alt_weights.is_file():
            resolved_weights = str(alt_weights)

    # Load MobileNetV2 backbone (excluding ImageNet top)
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights=resolved_weights,
    )
    base_model._name = "mobilenetv2_backbone"

    # Configure backbone trainability
    base_model.trainable = not freeze_backbone

    # Feature extraction
    x = base_model(inputs, training=False)

    # Global Average Pooling (7x7x1280 -> 1280)
    x = layers.GlobalAveragePooling2D(name="global_average_pool")(x)

    kernel_reg = regularizers.l2(l2_reg) if l2_reg > 0 else None

    # Custom Classification Head
    for idx, units in enumerate(dense_units):
        x = layers.Dense(
            units,
            kernel_regularizer=kernel_reg,
            name=f"head_dense_{idx + 1}",
        )(x)
        if use_batch_norm:
            x = layers.BatchNormalization(name=f"head_bn_{idx + 1}")(x)
        x = layers.Activation("relu", name=f"head_relu_{idx + 1}")(x)
        if dropout_rate > 0:
            x = layers.Dropout(dropout_rate, name=f"head_dropout_{idx + 1}")(x)

    # Final Classification Output
    outputs = layers.Dense(
        num_classes,
        activation=output_activation,
        dtype="float32",
        name="class_probabilities" if output_activation == "softmax" else "logits",
    )(x)

    model = models.Model(inputs=inputs, outputs=outputs, name=model_name)

    trainable_count = sum(tf.size(w).numpy() for w in model.trainable_weights)
    non_trainable_count = sum(tf.size(w).numpy() for w in model.non_trainable_weights)

    logger.info(
        "Built %s (weights=%s, freeze_backbone=%s): %d total, %d trainable, %d non-trainable parameters.",
        model_name,
        weights,
        freeze_backbone,
        model.count_params(),
        trainable_count,
        non_trainable_count,
    )

    return model


def unfreeze_mobilenet_v2_for_finetuning(
    model: tf.keras.Model,
    unfreeze_from_layer: int = 100,
    learning_rate: float = 5e-5,
) -> tf.keras.Model:
    """Unfreeze top layers of the MobileNetV2 backbone for Stage B fine-tuning.

    Preserves BatchNormalization behavior:
    In accordance with modern transfer learning best practices, BatchNormalization
    layers within the backbone remain frozen (`layer.trainable = False`).
    This prevents the running mean and variance from being corrupted by small
    or noisy domain batches while allowing convolutional filters to specialize.

    Args:
        model: Trained Stage A MobileNetV2 model.
        unfreeze_from_layer: Integer index in backbone from which to make layers trainable.
        learning_rate: Reduced learning rate for gentle fine-tuning (e.g. 5e-5).

    Returns:
        Re-compiled model ready for fine-tuning.
    """
    # Locate backbone within model
    backbone = None
    for layer in model.layers:
        if isinstance(layer, tf.keras.Model) or "mobilenetv2" in layer.name:
            backbone = layer
            break

    if backbone is None:
        raise ValueError("Could not find MobileNetV2 backbone in model layers.")

    # Unfreeze backbone
    backbone.trainable = True

    total_layers = len(backbone.layers)
    unfrozen_count = 0
    bn_frozen_count = 0

    for idx, layer in enumerate(backbone.layers):
        if idx < unfreeze_from_layer:
            layer.trainable = False
        else:
            # Preserve BatchNormalization in inference mode
            if isinstance(layer, layers.BatchNormalization):
                layer.trainable = False
                bn_frozen_count += 1
            else:
                layer.trainable = True
                unfrozen_count += 1

    # Recompile with small learning rate
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=False),
        metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name="accuracy")],
    )

    logger.info(
        "Fine-tuning configuration applied: %d backbone layers unfrozen (from layer %d / %d). "
        "%d BatchNorm layers kept frozen. Recompiled with Adam (lr=%.1e).",
        unfrozen_count,
        unfreeze_from_layer,
        total_layers,
        bn_frozen_count,
        learning_rate,
    )

    return model


def build_mobilenet_v2_from_config(config: Dict[str, Any]) -> tf.keras.Model:
    """Instantiate MobileNetV2 using hyperparameters defined in config.yaml."""
    model_cfg = config.get("models", {}).get("mobilenet_v2", {})
    ds_cfg = config.get("dataset", {})

    image_size = ds_cfg.get("image_size", [224, 224])
    channels = ds_cfg.get("channels", 3)
    num_classes = len(ds_cfg.get("classes", [])) or model_cfg.get("num_classes", 9)

    return build_mobilenet_v2(
        input_shape=(image_size[0], image_size[1], channels),
        num_classes=num_classes,
        weights=model_cfg.get("weights", "imagenet"),
        freeze_backbone=model_cfg.get("phase1", {}).get("freeze_backbone", True),
        dense_units=tuple(model_cfg.get("dense_units", [256])),
        dropout_rate=model_cfg.get("dropout_rate", 0.3),
        output_activation="softmax",
    )
