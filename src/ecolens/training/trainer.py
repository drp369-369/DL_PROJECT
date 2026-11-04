"""Training orchestrator and callback manager for EcoLens AI.

Manages deterministic seed initialization, compilation, early stopping,
model checkpointing, learning rate decay, metric logging, and learning curve plotting.
"""

import json
import os
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf

from ecolens.utils.logger import get_logger
from ecolens.utils.paths import (
    ARTIFACTS_MODELS_DIR,
    PROJECT_ROOT,
    RESULTS_FIGURES_DIR,
    RESULTS_METRICS_DIR,
)

logger = get_logger(__name__)


def set_reproducibility_seeds(seed: int = 42) -> None:
    """Configure deterministic random seeds across Python, NumPy, and TensorFlow.

    Note on Hardware Non-determinism:
    While algorithmic seeds guarantee deterministic sample shuffling and weight
    initialization, certain GPU atomic operations (e.g. CuDNN backward passes for convolutions)
    may introduce slight floating-point variability across hardware platforms.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    logger.info("Deterministic random seeds configured (seed=%d).", seed)


def plot_training_curves(history: Dict[str, List[float]], output_path: Path) -> None:
    """Plot and save training and validation loss and accuracy curves."""
    epochs = range(1, len(history.get("loss", [])) + 1)
    if not epochs:
        logger.warning("Empty history; skipping training curve generation.")
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5), dpi=300)

    # 1. Loss Curve
    ax1.plot(epochs, history.get("loss", []), label="Training Loss", color="#1f77b4", linewidth=2)
    if "val_loss" in history:
        ax1.plot(epochs, history["val_loss"], label="Validation Loss", color="#d62728", linewidth=2, linestyle="--")
    ax1.set_title("Cross-Entropy Loss vs. Epochs", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Epoch", fontsize=10)
    ax1.set_ylabel("Loss", fontsize=10)
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(frameon=True)

    # 2. Accuracy Curve
    acc_key = "accuracy" if "accuracy" in history else "categorical_accuracy"
    val_acc_key = f"val_{acc_key}"

    if acc_key in history:
        ax2.plot(epochs, history[acc_key], label="Training Accuracy", color="#2ca02c", linewidth=2)
    if val_acc_key in history:
        ax2.plot(epochs, history[val_acc_key], label="Validation Accuracy", color="#ff7f0e", linewidth=2, linestyle="--")
    ax2.set_title("Categorical Accuracy vs. Epochs", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Epoch", fontsize=10)
    ax2.set_ylabel("Accuracy", fontsize=10)
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(frameon=True)

    plt.suptitle("EcoLens Custom CNN — Training & Validation Trajectory", fontsize=13, fontweight="bold", y=0.98)
    plt.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    logger.info("Saved training curves plot to: %s", output_path)


class ModelTrainer:
    """End-to-end trainer managing callbacks, checkpoints, and logs."""

    def __init__(
        self,
        model: tf.keras.Model,
        learning_rate: float = 0.0005,
        checkpoint_dir: Optional[Path] = None,
        results_dir: Optional[Path] = None,
        model_name: str = "custom_cnn",
        architecture: str = "Custom_CNN_Baseline",
    ):
        self.model = model
        self.learning_rate = learning_rate
        self.checkpoint_dir = checkpoint_dir or ARTIFACTS_MODELS_DIR
        self.results_dir = results_dir or RESULTS_METRICS_DIR
        self.figures_dir = RESULTS_FIGURES_DIR
        self.model_name = model_name
        self.architecture = architecture

        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.figures_dir.mkdir(parents=True, exist_ok=True)

        self.best_checkpoint_path = self.checkpoint_dir / f"{model_name}_best.keras"
        self.history_csv_path = self.results_dir / f"{model_name}_history.csv"
        self.history_json_path = self.results_dir / f"{model_name}_history.json"
        self.curves_plot_path = self.figures_dir / f"{model_name}_training_curves.png"
        self.metadata_path = self.checkpoint_dir / f"{model_name}_metadata.json"

    def compile(self) -> None:
        """Compile model with Adam optimizer and SparseCategoricalCrossentropy."""
        optimizer = tf.keras.optimizers.Adam(learning_rate=self.learning_rate)
        loss = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=False)
        metrics = [
            tf.keras.metrics.SparseCategoricalAccuracy(name="accuracy"),
        ]

        self.model.compile(optimizer=optimizer, loss=loss, metrics=metrics)
        logger.info(
            "Model compiled with Adam (lr=%.5f) and SparseCategoricalCrossentropy.",
            self.learning_rate,
        )

    def get_callbacks(
        self,
        early_stopping_patience: int = 7,
        lr_decay_patience: int = 3,
        lr_decay_factor: float = 0.5,
    ) -> List[tf.keras.callbacks.Callback]:
        """Construct standard training callbacks."""
        callbacks: List[tf.keras.callbacks.Callback] = [
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=early_stopping_patience,
                restore_best_weights=True,
                verbose=1,
            ),
            tf.keras.callbacks.ModelCheckpoint(
                filepath=str(self.best_checkpoint_path),
                monitor="val_loss",
                save_best_only=True,
                save_weights_only=False,
                verbose=1,
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss",
                factor=lr_decay_factor,
                patience=lr_decay_patience,
                min_lr=1e-6,
                verbose=1,
            ),
            tf.keras.callbacks.CSVLogger(
                filename=str(self.history_csv_path),
                separator=",",
                append=False,
            ),
        ]
        return callbacks

    def train(
        self,
        train_ds: tf.data.Dataset,
        val_ds: tf.data.Dataset,
        epochs: int = 30,
        callbacks: Optional[List[tf.keras.callbacks.Callback]] = None,
        class_mapping: Optional[List[str]] = None,
    ) -> tf.keras.callbacks.History:
        """Execute model training loop and record history and metadata."""
        if callbacks is None:
            callbacks = self.get_callbacks()

        start_time = time.time()
        logger.info("Initiating training for %s (%d epochs)...", self.model_name, epochs)

        history = self.model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=epochs,
            callbacks=callbacks,
            verbose=1,
        )

        duration_sec = round(time.time() - start_time, 2)
        logger.info("Training concluded in %.2f seconds.", duration_sec)

        # Convert history dict to serializable format
        history_dict = {k: [float(v) for v in vals] for k, vals in history.history.items()}

        # Save JSON history
        with open(self.history_json_path, "w", encoding="utf-8") as f:
            json.dump(history_dict, f, indent=2)

        # Plot curves
        plot_training_curves(history_dict, self.curves_plot_path)

        # Save configuration metadata alongside model
        best_epoch = int(np.argmin(history_dict.get("val_loss", [0]))) + 1
        best_val_loss = float(np.min(history_dict.get("val_loss", [0.0])))
        best_val_acc = float(history_dict.get("val_accuracy", [0.0])[best_epoch - 1]) if "val_accuracy" in history_dict else 0.0

        try:
            ckpt_rel_str = str(self.best_checkpoint_path.relative_to(PROJECT_ROOT))
        except ValueError:
            ckpt_rel_str = str(self.best_checkpoint_path)

        metadata = {
            "model_name": self.model_name,
            "architecture": self.architecture,
            "epochs_completed": len(history_dict.get("loss", [])),
            "training_duration_seconds": duration_sec,
            "best_epoch": best_epoch,
            "best_val_loss": round(best_val_loss, 4),
            "best_val_accuracy": round(best_val_acc, 4),
            "initial_learning_rate": self.learning_rate,
            "class_mapping": class_mapping or [],
            "checkpoint_path": ckpt_rel_str,
        }

        with open(self.metadata_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)

        logger.info("Saved metadata to: %s", self.metadata_path)
        logger.info(
            "Best Validation Epoch %d: val_loss=%.4f, val_acc=%.4f",
            best_epoch,
            best_val_loss,
            best_val_acc,
        )

        return history
