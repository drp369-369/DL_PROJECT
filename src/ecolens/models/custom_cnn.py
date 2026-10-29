"""Custom CNN baseline architecture for EcoLens AI.

Trained from scratch on RealWaste (no pre-trained weights).
Incorporates stacked Conv-BN-ReLU-Pool blocks, Global Average Pooling,
Dropout regularization, and a 9-class Softmax classification head.
"""

from typing import Any, Dict, List, Optional, Tuple

import tensorflow as tf
from tensorflow.keras import layers, models, regularizers

from ecolens.utils.logger import get_logger

logger = get_logger(__name__)


def build_custom_cnn(
    input_shape: Tuple[int, int, int] = (224, 224, 3),
    num_classes: int = 9,
    conv_blocks: Optional[List[Dict[str, Any]]] = None,
    dense_units: Tuple[int, ...] = (256, 128),
    dropout_rate: float = 0.4,
    use_batch_norm: bool = True,
    l2_reg: float = 1e-4,
    last_conv_name: str = "conv2d_last",
) -> tf.keras.Model:
    """Build and return a custom CNN baseline model.

    Architectural Rationale:
    1. Stacked Convolutional Blocks: Progressively extract hierarchical features:
       - Block 1 (32 filters): Low-level edges, specular highlights.
       - Block 2 (64 filters): Material textures (cardboard grooves, metallic sheen, plastic reflections).
       - Block 3 (128 filters): Object contours and localized geometry.
       - Block 4 (256 filters): Higher-level semantic patterns (bottle caps, stems, food textures).
    2. Batch Normalization: Stabilizes inter-layer activations, mitigates internal
       covariate shift, acts as mild regularization, and accelerates convergence.
    3. Global Average Pooling (GAP): Averages each 2D feature map into a single scalar.
       Compared to standard Flattening (which adds millions of parameters), GAP reduces
       overfitting on moderate datasets (~4.7k images) and provides clean spatial activations
       for downstream Grad-CAM attribution.
    4. Dropout (0.4): Regularizes dense classification heads by preventing feature co-adaptation.
    5. No Pretrained Weights: Serves as a pure, scratch-trained baseline to measure
       transfer learning gains in subsequent phases.

    Args:
        input_shape: Input image tensor dimensions (height, width, channels).
        num_classes: Number of categorical waste classes (9 for RealWaste).
        conv_blocks: Custom list of block filter configurations, or None for defaults.
        dense_units: Number of hidden units in fully connected projection layers.
        dropout_rate: Dropout probability applied before dense layers.
        use_batch_norm: Whether to insert BatchNormalization before activation.
        l2_reg: Weight decay factor for convolutional kernels.
        last_conv_name: Explicit name assigned to final conv layer for Grad-CAM hooking.

    Returns:
        Compiled or uncompiled tf.keras.Model instance.
    """
    if conv_blocks is None:
        conv_blocks = [
            {"filters": 32, "kernel_size": (3, 3), "pool_size": (2, 2)},
            {"filters": 64, "kernel_size": (3, 3), "pool_size": (2, 2)},
            {"filters": 128, "kernel_size": (3, 3), "pool_size": (2, 2)},
            {"filters": 256, "kernel_size": (3, 3), "pool_size": (2, 2)},
        ]

    inputs = layers.Input(shape=input_shape, name="input_image")
    x = inputs

    kernel_reg = regularizers.l2(l2_reg) if l2_reg > 0 else None

    # Stack Convolutional Blocks
    for idx, block in enumerate(conv_blocks):
        filters = block.get("filters", 32 * (2 ** idx))
        kernel_size = block.get("kernel_size", (3, 3))
        pool_size = block.get("pool_size", (2, 2))
        is_last_block = idx == len(conv_blocks) - 1

        conv_name = last_conv_name if is_last_block else f"conv2d_block{idx + 1}"

        x = layers.Conv2D(
            filters=filters,
            kernel_size=kernel_size,
            padding="same",
            kernel_regularizer=kernel_reg,
            name=conv_name,
        )(x)

        if use_batch_norm:
            x = layers.BatchNormalization(name=f"bn_block{idx + 1}")(x)

        x = layers.Activation("relu", name=f"relu_block{idx + 1}")(x)
        x = layers.MaxPooling2D(pool_size=pool_size, name=f"maxpool_block{idx + 1}")(x)

    # Classification Head with Global Average Pooling
    x = layers.GlobalAveragePooling2D(name="global_average_pool")(x)

    for d_idx, units in enumerate(dense_units):
        x = layers.Dense(units, kernel_regularizer=kernel_reg, name=f"dense_{d_idx + 1}")(x)
        if use_batch_norm:
            x = layers.BatchNormalization(name=f"bn_dense_{d_idx + 1}")(x)
        x = layers.Activation("relu", name=f"relu_dense_{d_idx + 1}")(x)
        if dropout_rate > 0:
            x = layers.Dropout(dropout_rate, name=f"dropout_{d_idx + 1}")(x)

    outputs = layers.Dense(
        num_classes,
        activation="softmax",
        dtype="float32",
        name="class_probabilities",
    )(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="EcoLens_Custom_CNN")
    logger.info("Custom CNN initialized successfully with %d parameters.", model.count_params())
    return model


def build_custom_cnn_from_config(config: Dict[str, Any]) -> tf.keras.Model:
    """Instantiate Custom CNN using hyperparameter values from config.yaml."""
    model_cfg = config.get("models", {}).get("custom_cnn", {})
    ds_cfg = config.get("dataset", {})

    image_size = ds_cfg.get("image_size", [224, 224])
    channels = ds_cfg.get("channels", 3)
    num_classes = len(ds_cfg.get("classes", [])) or model_cfg.get("num_classes", 9)

    return build_custom_cnn(
        input_shape=(image_size[0], image_size[1], channels),
        num_classes=num_classes,
        conv_blocks=model_cfg.get("conv_blocks"),
        dense_units=tuple(model_cfg.get("dense_units", [256, 128])),
        dropout_rate=model_cfg.get("dropout_rate", 0.4),
        last_conv_name=model_cfg.get("last_conv_layer", "conv2d_last"),
    )
