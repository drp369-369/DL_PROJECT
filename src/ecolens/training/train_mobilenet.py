"""Two-Stage Transfer Learning Pipeline for EcoLens MobileNetV2.

Stage A (Feature Extraction):
- Backbone frozen with ImageNet weights.
- Train newly added GlobalAveragePooling2D + Dense + Dropout classifier head.
- Adam optimizer with standard learning rate (e.g. 1e-3).

Stage B (Fine-Tuning):
- Unfreeze top backbone layers (layer 100 onwards).
- BatchNormalization layers kept frozen to preserve running statistics.
- Adam optimizer with small learning rate (e.g. 5e-5).
- ModelCheckpoint saves the best performing weights on validation loss.

Usage:
    python -m ecolens.training.train_mobilenet --epochs-s1 15 --epochs-s2 10 --batch-size 32
    python -m ecolens.training.train_mobilenet --smoke-test
"""

import argparse
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from ecolens.models.mobilenet import (
    build_mobilenet_v2_from_config,
    unfreeze_mobilenet_v2_for_finetuning,
)
from ecolens.training.dataset import create_dataset_from_manifest
from ecolens.training.trainer import set_reproducibility_seeds
from ecolens.utils.config import load_config
from ecolens.utils.logger import get_logger, setup_logging
from ecolens.utils.paths import (
    ARTIFACTS_MODELS_DIR,
    DATA_MANIFESTS_DIR,
    PROJECT_ROOT,
    RESULTS_FIGURES_DIR,
    RESULTS_METRICS_DIR,
)

logger = get_logger(__name__)


def plot_combined_transfer_curves(
    history_s1: Dict[str, List[float]],
    history_s2: Optional[Dict[str, List[float]]],
    output_path: Path,
) -> None:
    """Plot and save training trajectory spanning Stage A and Stage B."""
    s1_epochs = len(history_s1.get("loss", []))
    s2_epochs = len(history_s2.get("loss", [])) if history_s2 else 0

    total_epochs = s1_epochs + s2_epochs
    if total_epochs == 0:
        return

    epochs_range = list(range(1, total_epochs + 1))

    # Combine losses
    loss = history_s1.get("loss", []) + (history_s2.get("loss", []) if history_s2 else [])
    val_loss = history_s1.get("val_loss", []) + (history_s2.get("val_loss", []) if history_s2 else [])

    # Combine accuracies
    acc_key = "accuracy" if "accuracy" in history_s1 else "sparse_categorical_accuracy"
    val_acc_key = f"val_{acc_key}"

    acc = history_s1.get(acc_key, []) + (history_s2.get(acc_key, []) if history_s2 else [])
    val_acc = history_s1.get(val_acc_key, []) + (history_s2.get(val_acc_key, []) if history_s2 else [])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5), dpi=300)

    # 1. Loss
    ax1.plot(epochs_range, loss, label="Training Loss", color="#1f77b4", linewidth=2)
    ax1.plot(epochs_range, val_loss, label="Validation Loss", color="#d62728", linewidth=2, linestyle="--")
    if s2_epochs > 0:
        ax1.axvline(x=s1_epochs + 0.5, color="gray", linestyle=":", label="Stage B Start (Fine-tune)")
    ax1.set_title("Cross-Entropy Loss (Stage A + B)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Epoch", fontsize=10)
    ax1.set_ylabel("Loss", fontsize=10)
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(frameon=True)

    # 2. Accuracy
    ax2.plot(epochs_range, acc, label="Training Accuracy", color="#2ca02c", linewidth=2)
    ax2.plot(epochs_range, val_acc, label="Validation Accuracy", color="#ff7f0e", linewidth=2, linestyle="--")
    if s2_epochs > 0:
        ax2.axvline(x=s1_epochs + 0.5, color="gray", linestyle=":", label="Stage B Start (Fine-tune)")
    ax2.set_title("Classification Accuracy (Stage A + B)", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Epoch", fontsize=10)
    ax2.set_ylabel("Accuracy", fontsize=10)
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(frameon=True)

    plt.suptitle("EcoLens MobileNetV2 — Transfer Learning Trajectory", fontsize=13, fontweight="bold", y=0.98)
    plt.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    logger.info("Saved combined training curves to: %s", output_path)


def run_mobilenet_training(
    epochs_stage1: int = 15,
    epochs_stage2: int = 10,
    batch_size: int = 32,
    lr_stage1: float = 0.001,
    lr_stage2: float = 0.00005,
    unfreeze_from: int = 100,
    manifest_dir: Optional[Path] = None,
    seed: int = 42,
    smoke_test: bool = False,
    skip_stage2: bool = False,
) -> tf.keras.Model:
    """Execute end-to-end two-stage transfer learning for MobileNetV2."""
    config = load_config()
    classes = config.get("dataset", {}).get("classes", [])
    img_size = tuple(config.get("dataset", {}).get("image_size", [224, 224]))

    manifest_root = manifest_dir or DATA_MANIFESTS_DIR
    train_manifest = manifest_root / "train_manifest.csv"
    val_manifest = manifest_root / "val_manifest.csv"

    if not train_manifest.is_file() or not val_manifest.is_file():
        raise FileNotFoundError(f"Manifests missing in {manifest_root}")

    set_reproducibility_seeds(seed=seed)

    effective_s1_epochs = 1 if smoke_test else epochs_stage1
    effective_s2_epochs = 1 if smoke_test else epochs_stage2
    effective_batch = 4 if smoke_test else batch_size

    # 1. Build tf.data datasets with MobileNetV2 preprocessing
    logger.info("Preparing datasets with MobileNetV2 preprocessing (scaled to [-1, 1])...")
    train_ds = create_dataset_from_manifest(
        manifest_path=train_manifest,
        target_size=img_size,
        batch_size=effective_batch,
        is_training=True,
        seed=seed,
        preprocess_mode="mobilenet_v2",
    )
    val_ds = create_dataset_from_manifest(
        manifest_path=val_manifest,
        target_size=img_size,
        batch_size=effective_batch,
        is_training=False,
        seed=seed,
        preprocess_mode="mobilenet_v2",
    )

    if smoke_test:
        logger.info("SMOKE TEST MODE: Truncating datasets to 2 train / 1 val batches.")
        train_ds = train_ds.take(2)
        val_ds = val_ds.take(1)

    # 2. Build model with frozen backbone
    logger.info("Instantiating MobileNetV2 transfer model (Stage A: Frozen Backbone)...")
    model = build_mobilenet_v2_from_config(config)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr_stage1),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=False),
        metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name="accuracy")],
    )

    stage1_ckpt = ARTIFACTS_MODELS_DIR / "mobilenetv2_p1.keras"
    best_ckpt = ARTIFACTS_MODELS_DIR / "mobilenetv2_best.keras"
    history_csv = RESULTS_METRICS_DIR / "mobilenetv2_history.csv"
    history_json = RESULTS_METRICS_DIR / "mobilenetv2_history.json"
    curves_png = RESULTS_FIGURES_DIR / "mobilenetv2_training_curves.png"
    metadata_json = ARTIFACTS_MODELS_DIR / "mobilenetv2_metadata.json"

    # Stage A Callbacks
    callbacks_s1 = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(stage1_ckpt),
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-5,
            verbose=1,
        ),
    ]

    start_time = time.time()
    logger.info("--- Starting Stage A: Feature Extraction (%d epochs, lr=%.4f) ---", effective_s1_epochs, lr_stage1)
    history_s1_obj = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=effective_s1_epochs,
        callbacks=callbacks_s1,
        verbose=1,
    )
    s1_history = {k: [float(v) for v in vals] for k, vals in history_s1_obj.history.items()}
    best_s1_val_loss = float(np.min(s1_history.get("val_loss", [0.0])))
    best_s1_val_acc = float(np.max(s1_history.get("val_accuracy", [0.0])))
    logger.info("Stage A Concluded: Best Val Loss=%.4f, Best Val Acc=%.4f", best_s1_val_loss, best_s1_val_acc)

    history_s2_obj = None
    s2_history = None

    # 3. Stage B: Fine-tuning
    if not skip_stage2 and effective_s2_epochs > 0:
        logger.info(
            "--- Starting Stage B: Fine-Tuning (%d epochs, lr=%.1e, unfreeze from layer %d) ---",
            effective_s2_epochs,
            lr_stage2,
            unfreeze_from,
        )
        model = unfreeze_mobilenet_v2_for_finetuning(
            model=model,
            unfreeze_from_layer=unfreeze_from,
            learning_rate=lr_stage2,
        )

        callbacks_s2 = [
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=4,
                restore_best_weights=True,
                verbose=1,
            ),
            tf.keras.callbacks.ModelCheckpoint(
                filepath=str(best_ckpt),
                monitor="val_loss",
                save_best_only=True,
                verbose=1,
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss",
                factor=0.5,
                patience=2,
                min_lr=1e-6,
                verbose=1,
            ),
        ]

        history_s2_obj = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=effective_s2_epochs,
            callbacks=callbacks_s2,
            verbose=1,
        )
        s2_history = {k: [float(v) for v in vals] for k, vals in history_s2_obj.history.items()}

    total_duration = round(time.time() - start_time, 2)

    # Save best model to canonical path if not saved by checkpoint (e.g. if stage 2 skipped or single epoch)
    if not best_ckpt.is_file() or skip_stage2:
        model.save(best_ckpt)
        logger.info("Saved best model directly to: %s", best_ckpt)

    # Combine histories for logging
    combined_history = {}
    for k in s1_history:
        combined_history[k] = s1_history[k] + (s2_history.get(k, []) if s2_history else [])

    with open(history_json, "w", encoding="utf-8") as f:
        json.dump(combined_history, f, indent=2)

    # Plot curves
    plot_combined_transfer_curves(s1_history, s2_history, curves_png)

    # Compute best metrics
    best_overall_val_loss = float(np.min(combined_history.get("val_loss", [0.0])))
    best_overall_val_acc = float(np.max(combined_history.get("val_accuracy", [0.0])))

    # Save comprehensive metadata
    metadata = {
        "model_name": "mobilenet_v2",
        "architecture": "MobileNetV2_Transfer_Learning",
        "backbone": "MobileNetV2 (ImageNet pre-trained)",
        "input_shape": [img_size[0], img_size[1], 3],
        "preprocessing": "tf.keras.applications.mobilenet_v2.preprocess_input [-1.0, 1.0]",
        "total_epochs": len(combined_history.get("loss", [])),
        "stage1_epochs": len(s1_history.get("loss", [])),
        "stage2_epochs": len(s2_history.get("loss", [])) if s2_history else 0,
        "training_duration_seconds": total_duration,
        "best_val_loss": round(best_overall_val_loss, 4),
        "best_val_accuracy": round(best_overall_val_acc, 4),
        "stage1_best_val_loss": round(best_s1_val_loss, 4),
        "stage1_best_val_acc": round(best_s1_val_acc, 4),
        "lr_stage1": lr_stage1,
        "lr_stage2": lr_stage2,
        "unfreeze_from_layer": unfreeze_from,
        "total_parameters": int(model.count_params()),
        "class_mapping": classes,
        "checkpoint_path": str(best_ckpt.relative_to(PROJECT_ROOT)),
        "stage1_checkpoint_path": str(stage1_ckpt.relative_to(PROJECT_ROOT)),
        "environment": {
            "tensorflow_version": tf.__version__,
            "python_version": sys.version.split()[0],
            "os": platform.system(),
            "platform_release": platform.release(),
        },
    }

    with open(metadata_json, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    logger.info("Saved MobileNetV2 metadata to: %s", metadata_json)
    logger.info("Transfer learning completed successfully in %.2f seconds.", total_duration)

    return model


def main() -> None:
    """Parse CLI arguments and initiate training."""
    setup_logging()
    parser = argparse.ArgumentParser(description="Train MobileNetV2 Transfer Learning for EcoLens AI")
    parser.add_argument("--epochs-s1", type=int, default=15, help="Number of Stage A epochs")
    parser.add_argument("--epochs-s2", type=int, default=10, help="Number of Stage B epochs")
    parser.add_argument("--batch-size", type=int, default=32, help="Mini-batch size")
    parser.add_argument("--lr-s1", type=float, default=0.001, help="Stage A learning rate")
    parser.add_argument("--lr-s2", type=float, default=0.00005, help="Stage B learning rate")
    parser.add_argument("--unfreeze-from", type=int, default=100, help="Backbone layer index to unfreeze")
    parser.add_argument("--smoke-test", action="store_true", help="Fast smoke test with 1 epoch & 2 batches")
    parser.add_argument("--skip-stage2", action="store_true", help="Skip fine-tuning Stage B")
    args = parser.parse_args()

    run_mobilenet_training(
        epochs_stage1=args.epochs_s1,
        epochs_stage2=args.epochs_s2,
        batch_size=args.batch_size,
        lr_stage1=args.lr_s1,
        lr_stage2=args.lr_s2,
        unfreeze_from=args.unfreeze_from,
        smoke_test=args.smoke_test,
        skip_stage2=args.skip_stage2,
    )


if __name__ == "__main__":
    main()

