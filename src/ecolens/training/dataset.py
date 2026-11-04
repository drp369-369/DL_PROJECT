"""TensorFlow Dataset pipeline for EcoLens AI.

Consumes Phase 1 split manifests, decodes and resizes images uniformly,
applies data augmentation strictly to training samples, and provides
deterministic preprocessing for validation and test sets.
"""

from pathlib import Path
from typing import Optional, Tuple

import pandas as pd
import tensorflow as tf

from ecolens.utils.logger import get_logger
from ecolens.utils.paths import PROJECT_ROOT

logger = get_logger(__name__)


def build_augmentation_layer(seed: int = 42) -> tf.keras.Sequential:
    """Construct data augmentation pipeline strictly for training data.

    Augmentations reflect authentic landfill conveyor and outdoor conditions:
    - Random horizontal flip: items can lie in any orientation.
    - Random rotation (±15°): natural orientation variability.
    - Random zoom (±10%): variable camera distance.
    - Random contrast/brightness: variable lighting in recycling sorting facilities.
    """
    return tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal", seed=seed),
            tf.keras.layers.RandomRotation(0.04, seed=seed + 1),  # ~15 degrees
            tf.keras.layers.RandomZoom(0.08, seed=seed + 2),
            tf.keras.layers.RandomContrast(0.1, seed=seed + 3),
        ],
        name="training_augmentation",
    )


def load_and_preprocess_image(
    filepath: tf.Tensor,
    label: tf.Tensor,
    target_size: Tuple[int, int] = (224, 224),
    preprocess_mode: str = "rescale",
) -> Tuple[tf.Tensor, tf.Tensor]:
    """Read image bytes from disk, decode JPEG/PNG, resize, and scale appropriately.

    Args:
        filepath: Tensor string path to image file.
        label: Class index tensor.
        target_size: Desired (height, width) tuple.
        preprocess_mode: Preprocessing strategy:
            - "rescale": Scale pixels to [0.0, 1.0] (default, for Custom CNN).
            - "mobilenet_v2": Scale pixels to [-1.0, 1.0] using tf.keras.applications.mobilenet_v2.preprocess_input.
            - "raw": Keep pixel values in [0.0, 255.0] as float32.
    """
    img_bytes = tf.io.read_file(filepath)
    # Decode image to 3 channels RGB
    img = tf.io.decode_image(img_bytes, channels=3, expand_animations=False)
    # Ensure shape is known for downstream graph compilation
    img.set_shape([None, None, 3])
    # Resize to canonical resolution
    img = tf.image.resize(img, target_size, method="bilinear")
    img = tf.cast(img, tf.float32)

    if preprocess_mode == "rescale":
        img = img / 255.0
    elif preprocess_mode == "mobilenet_v2":
        img = tf.keras.applications.mobilenet_v2.preprocess_input(img)
    elif preprocess_mode == "raw":
        pass
    else:
        raise ValueError(f"Unknown preprocess_mode: {preprocess_mode}. Expected 'rescale', 'mobilenet_v2', or 'raw'.")

    return img, label


def create_dataset_from_manifest(
    manifest_path: Path,
    target_size: Tuple[int, int] = (224, 224),
    batch_size: int = 32,
    is_training: bool = False,
    shuffle_buffer: int = 1000,
    seed: int = 42,
    base_dir: Optional[Path] = None,
    preprocess_mode: str = "rescale",
) -> tf.data.Dataset:
    """Create a high-performance tf.data.Dataset from a CSV split manifest.

    Args:
        manifest_path: Path to train_manifest.csv, val_manifest.csv, or test_manifest.csv.
        target_size: Image height and width (e.g. 224, 224).
        batch_size: Mini-batch size.
        is_training: If True, applies shuffle and stochastic data augmentation.
        shuffle_buffer: Number of records to buffer for shuffling.
        seed: Random seed for shuffling and augmentations.
        base_dir: Project root directory for relative filepath resolution.
        preprocess_mode: Preprocessing convention ('rescale', 'mobilenet_v2', or 'raw').

    Returns:
        Batched, prefetched tf.data.Dataset instance.
    """
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Split manifest not found at: {manifest_path}. "
            "Please run Phase 1 splitting first (`python -m ecolens.data.splitting`)."
        )

    df = pd.read_csv(manifest_path)
    required_cols = {"filepath", "label_idx"}
    if not required_cols.issubset(df.columns):
        raise ValueError(f"Manifest {manifest_path} must contain columns {required_cols}; got {df.columns.tolist()}")

    root = base_dir or PROJECT_ROOT

    # Resolve full absolute paths
    full_paths = [str((root / p).resolve()) for p in df["filepath"]]
    labels = df["label_idx"].astype(int).tolist()

    logger.info(
        "Creating dataset from %s (%d records, is_training=%s, batch_size=%d)...",
        manifest_path.name,
        len(full_paths),
        is_training,
        batch_size,
    )

    dataset = tf.data.Dataset.from_tensor_slices((full_paths, labels))

    if is_training:
        dataset = dataset.shuffle(buffer_size=min(len(full_paths), shuffle_buffer), seed=seed, reshuffle_each_iteration=True)

    # Decode and preprocess
    dataset = dataset.map(
        lambda p, l: load_and_preprocess_image(
            p, l, target_size=target_size, preprocess_mode=preprocess_mode
        ),
        num_parallel_calls=tf.data.AUTOTUNE,
    )

    # Batching
    dataset = dataset.batch(batch_size, drop_remainder=False)

    # Apply data augmentation strictly to training batches
    if is_training:
        aug_layer = build_augmentation_layer(seed=seed)
        dataset = dataset.map(
            lambda x, y: (aug_layer(x, training=True), y),
            num_parallel_calls=tf.data.AUTOTUNE,
        )

    dataset = dataset.prefetch(buffer_size=tf.data.AUTOTUNE)
    return dataset
