"""Controlled Optimization Experiments for EcoLens AI 2.0 (Stage B).

Runs two isolated tracks using strictly train_manifest.csv and val_manifest.csv:
- Track 1: Fast controlled ablations on cached MobileNetV2 1280-dim GAP features
  (7 optimizers, 5 LR schedules, 5 regularization variants).
- Track 2: End-to-end two-stage MobileNetV2 fine-tuning experiments
  (extended schedule, train-only class weighting + organic augmentation, focal loss).

Never touches test_manifest.csv or original artifacts/models/ checkpoints.
"""

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.utils.class_weight import compute_class_weight
import tensorflow as tf
from tensorflow.keras import layers, models, regularizers

from ecolens.models.mobilenet import (
    build_mobilenet_v2,
    unfreeze_mobilenet_v2_for_finetuning,
)
from ecolens.training.dataset import create_dataset_from_manifest
from ecolens.training.trainer import set_reproducibility_seeds
from ecolens.utils.config import load_config
from ecolens.utils.logger import get_logger, setup_logging
from ecolens.utils.paths import ARTIFACTS_DIR, DATA_MANIFESTS_DIR, PROJECT_ROOT, RESULTS_DIR

logger = get_logger(__name__)

EXP_ARTIFACTS_DIR = ARTIFACTS_DIR / "experiments"
EXP_RESULTS_DIR = RESULTS_DIR / "experiments"


def compute_val_metrics(y_true: np.ndarray, y_probs: np.ndarray, classes: List[str]) -> Dict[str, Any]:
    """Compute validation accuracy, macro/weighted F1, and per-class Food Organics metrics."""
    y_pred = np.argmax(y_probs, axis=1)
    acc = float(accuracy_score(y_true, y_pred))
    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    _, _, f1_weighted, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )
    p_cls, r_cls, f1_cls, sup_cls = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(len(classes))), zero_division=0
    )
    food_idx = classes.index("Food Organics")
    per_class = {
        cls_name: {
            "precision": round(float(p_cls[i]), 4),
            "recall": round(float(r_cls[i]), 4),
            "f1_score": round(float(f1_cls[i]), 4),
            "support": int(sup_cls[i]),
        }
        for i, cls_name in enumerate(classes)
    }
    return {
        "val_accuracy": round(acc, 4),
        "val_macro_precision": round(float(p_macro), 4),
        "val_macro_recall": round(float(r_macro), 4),
        "val_macro_f1": round(float(f1_macro), 4),
        "val_weighted_f1": round(float(f1_weighted), 4),
        "food_organics_precision": round(float(p_cls[food_idx]), 4),
        "food_organics_recall": round(float(r_cls[food_idx]), 4),
        "food_organics_f1": round(float(f1_cls[food_idx]), 4),
        "per_class": per_class,
    }


def extract_or_load_gap_features(
    train_manifest: Path,
    val_manifest: Path,
    cache_dir: Path,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract 1280-dim ImageNet MobileNetV2 GAP features once and cache to disk."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / "mobilenetv2_gap_features.npz"
    if cache_file.is_file():
        logger.info("Loading cached bottleneck features from %s", cache_file)
        data = np.load(cache_file)
        return data["X_train"], data["y_train"], data["X_val"], data["y_val"]

    logger.info("Extracting 1280-dim MobileNetV2 GAP features for Track 1 ablations...")
    local_weights = (
        PROJECT_ROOT
        / ".keras"
        / "models"
        / "mobilenet_v2_weights_tf_dim_ordering_tf_kernels_1.0_224_no_top.h5"
    )
    weights_arg = str(local_weights) if local_weights.is_file() else "imagenet"
    backbone = tf.keras.applications.MobileNetV2(
        input_shape=(224, 224, 3), include_top=False, weights=weights_arg, pooling="avg"
    )
    backbone.trainable = False

    def _extract(manifest_path: Path) -> Tuple[np.ndarray, np.ndarray]:
        ds = create_dataset_from_manifest(
            manifest_path=manifest_path,
            target_size=(224, 224),
            batch_size=64,
            is_training=False,
            preprocess_mode="mobilenet_v2",
        )
        feats, labels = [], []
        for x_b, y_b in ds:
            feats.append(backbone(x_b, training=False).numpy())
            labels.append(y_b.numpy())
        return np.concatenate(feats, axis=0), np.concatenate(labels, axis=0)

    X_train, y_train = _extract(train_manifest)
    X_val, y_val = _extract(val_manifest)
    np.savez_compressed(cache_file, X_train=X_train, y_train=y_train, X_val=X_val, y_val=y_val)
    logger.info("Cached features: train=%s, val=%s", X_train.shape, X_val.shape)
    return X_train, y_train, X_val, y_val


def build_head_mlp(
    l1_reg: float = 0.0,
    l2_reg: float = 0.0,
    dropout_rate: float = 0.3,
    num_classes: int = 9,
) -> tf.keras.Model:
    """Build standardized classification head for Track 1 controlled comparisons."""
    reg = None
    if l1_reg > 0 or l2_reg > 0:
        reg = regularizers.L1L2(l1=l1_reg, l2=l2_reg)

    inputs = layers.Input(shape=(1280,))
    x = layers.Dense(256, activation="relu", kernel_regularizer=reg)(inputs)
    x = layers.BatchNormalization()(x)
    if dropout_rate > 0:
        x = layers.Dropout(dropout_rate)(x)
    outputs = layers.Dense(num_classes, activation="softmax", kernel_regularizer=reg)(x)
    return models.Model(inputs, outputs)


def run_track1_ablations(classes: List[str], seed: int = 42) -> Dict[str, Any]:
    """Run controlled optimizer, LR schedule, and regularization ablations on cached features."""
    X_train, y_train, X_val, y_val = extract_or_load_gap_features(
        DATA_MANIFESTS_DIR / "train_manifest.csv",
        DATA_MANIFESTS_DIR / "val_manifest.csv",
        EXP_ARTIFACTS_DIR / "feature_cache",
    )

    epochs = 20
    batch_size = 32
    steps_per_epoch = math.ceil(len(X_train) / batch_size)
    results: Dict[str, List[Dict[str, Any]]] = {
        "optimizers": [],
        "lr_schedules": [],
        "regularization": [],
    }

    def _run_head_exp(
        name: str,
        optimizer: tf.keras.optimizers.Optimizer,
        l1_reg: float = 0.0,
        l2_reg: float = 1e-4,
        dropout_rate: float = 0.3,
        callbacks: Optional[List[tf.keras.callbacks.Callback]] = None,
    ) -> Dict[str, Any]:
        set_reproducibility_seeds(seed)
        tf.keras.backend.clear_session()
        model = build_head_mlp(l1_reg=l1_reg, l2_reg=l2_reg, dropout_rate=dropout_rate)
        model.compile(
            optimizer=optimizer,
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        t0 = time.perf_counter()
        hist = model.fit(
            X_train,
            y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks or [],
            verbose=0,
        )
        elapsed = time.perf_counter() - t0
        y_probs = model.predict(X_val, batch_size=64, verbose=0)
        metrics = compute_val_metrics(y_val, y_probs, classes)
        metrics.update(
            {
                "experiment": name,
                "epochs_run": len(hist.history["loss"]),
                "final_train_acc": round(float(hist.history["accuracy"][-1]), 4),
                "best_val_loss": round(float(min(hist.history["val_loss"])), 4),
                "train_time_sec": round(elapsed, 2),
            }
        )
        logger.info(
            "[Track 1] %-26s | val_acc=%.4f | val_macro_f1=%.4f | food_rec=%.4f | %.2fs",
            name,
            metrics["val_accuracy"],
            metrics["val_macro_f1"],
            metrics["food_organics_recall"],
            elapsed,
        )
        return metrics

    # 1. Optimizers (7)
    opt_configs: List[Tuple[str, Callable[[], tf.keras.optimizers.Optimizer]]] = [
        ("SGD (lr=1e-2)", lambda: tf.keras.optimizers.SGD(learning_rate=1e-2)),
        ("SGD + Momentum (0.9)", lambda: tf.keras.optimizers.SGD(learning_rate=1e-2, momentum=0.9)),
        ("Nesterov Momentum (0.9)", lambda: tf.keras.optimizers.SGD(learning_rate=1e-2, momentum=0.9, nesterov=True)),
        ("AdaGrad (lr=1e-2)", lambda: tf.keras.optimizers.Adagrad(learning_rate=1e-2)),
        ("AdaDelta (lr=1.0)", lambda: tf.keras.optimizers.Adadelta(learning_rate=1.0)),
        ("RMSprop (lr=1e-3)", lambda: tf.keras.optimizers.RMSprop(learning_rate=1e-3)),
        ("Adam (lr=1e-3)", lambda: tf.keras.optimizers.Adam(learning_rate=1e-3)),
    ]
    for name, opt_fn in opt_configs:
        results["optimizers"].append(_run_head_exp(name, opt_fn()))

    # 2. LR Schedules (5) using Adam
    def _step_decay(epoch: int, lr: float) -> float:
        return 1e-3 * (0.5 ** (epoch // 5))

    def _exp_decay(epoch: int, lr: float) -> float:
        return 1e-3 * math.exp(-0.1 * epoch)

    cosine_sched = tf.keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=1e-3, decay_steps=epochs * steps_per_epoch, alpha=0.05
    )

    lr_configs = [
        ("Fixed LR (1e-3)", tf.keras.optimizers.Adam(learning_rate=1e-3), []),
        ("Step Decay", tf.keras.optimizers.Adam(learning_rate=1e-3), [tf.keras.callbacks.LearningRateScheduler(_step_decay)]),
        ("Exponential Decay", tf.keras.optimizers.Adam(learning_rate=1e-3), [tf.keras.callbacks.LearningRateScheduler(_exp_decay)]),
        (
            "ReduceLROnPlateau",
            tf.keras.optimizers.Adam(learning_rate=1e-3),
            [tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6)],
        ),
        ("Cosine Decay", tf.keras.optimizers.Adam(learning_rate=cosine_sched), []),
    ]
    for name, opt, cbs in lr_configs:
        results["lr_schedules"].append(_run_head_exp(name, opt, callbacks=cbs))

    # 3. Regularization (5) using Adam + ReduceLROnPlateau
    reg_configs = [
        ("No Regularization", 0.0, 0.0, 0.0, []),
        ("L1 (1e-4)", 1e-4, 0.0, 0.0, []),
        ("L2 (1e-4)", 0.0, 1e-4, 0.0, []),
        ("Dropout (0.4)", 0.0, 0.0, 0.4, []),
        (
            "L2 (1e-4) + Dropout (0.3) + EarlyStop",
            0.0,
            1e-4,
            0.3,
            [tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True)],
        ),
    ]
    for name, l1_r, l2_r, dr, cbs in reg_configs:
        results["regularization"].append(
            _run_head_exp(
                name,
                tf.keras.optimizers.Adam(learning_rate=1e-3),
                l1_reg=l1_r,
                l2_reg=l2_r,
                dropout_rate=dr,
                callbacks=cbs,
            )
        )

    EXP_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(EXP_RESULTS_DIR / "track1_ablations.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    flat_rows = []
    for group_name, rows in results.items():
        for r in rows:
            flat_rows.append({"group": group_name, **{k: v for k, v in r.items() if k != "per_class"}})
    pd.DataFrame(flat_rows).to_csv(EXP_RESULTS_DIR / "track1_ablations.csv", index=False)
    return results


def sparse_focal_loss(alpha_weights: np.ndarray, gamma: float = 2.0):
    """Sparse categorical focal loss with train-only alpha class weights."""
    alpha_tensor = tf.constant(alpha_weights, dtype=tf.float32)

    def _loss(y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
        y_true_int = tf.cast(tf.reshape(y_true, [-1]), tf.int32)
        y_pred_clipped = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)
        indices = tf.stack([tf.range(tf.shape(y_true_int)[0]), y_true_int], axis=1)
        p_t = tf.gather_nd(y_pred_clipped, indices)
        alpha_t = tf.gather(alpha_tensor, y_true_int)
        loss = -alpha_t * tf.pow(1.0 - p_t, gamma) * tf.math.log(p_t)
        return tf.reduce_mean(loss)

    return _loss


def run_track2_experiment(
    exp_id: str,
    classes: List[str],
    use_class_weights: bool = False,
    use_focal_loss: bool = False,
    stage1_epochs: int = 8,
    stage2_epochs: int = 8,
    seed: int = 42,
) -> Dict[str, Any]:
    """Train full two-stage MobileNetV2 in an isolated experiment directory."""
    set_reproducibility_seeds(seed)
    tf.keras.backend.clear_session()

    art_dir = EXP_ARTIFACTS_DIR / exp_id
    res_dir = EXP_RESULTS_DIR / exp_id
    art_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)

    train_manifest = DATA_MANIFESTS_DIR / "train_manifest.csv"
    val_manifest = DATA_MANIFESTS_DIR / "val_manifest.csv"

    train_df = pd.read_csv(train_manifest)
    train_labels = train_df["label_idx"].astype(int).to_numpy()
    raw_weights = compute_class_weight(
        class_weight="balanced", classes=np.arange(len(classes)), y=train_labels
    )
    class_weight_dict = {i: float(w) for i, w in enumerate(raw_weights)}

    train_ds = create_dataset_from_manifest(
        train_manifest, target_size=(224, 224), batch_size=32, is_training=True, seed=seed, preprocess_mode="mobilenet_v2"
    )
    val_ds = create_dataset_from_manifest(
        val_manifest, target_size=(224, 224), batch_size=32, is_training=False, seed=seed, preprocess_mode="mobilenet_v2"
    )

    model = build_mobilenet_v2(
        input_shape=(224, 224, 3),
        num_classes=len(classes),
        weights="imagenet",
        freeze_backbone=True,
        dense_units=(256,),
        dropout_rate=0.3,
        l2_reg=1e-4,
        model_name=exp_id,
    )

    loss_fn: Any = (
        sparse_focal_loss(raw_weights, gamma=2.0) if use_focal_loss else "sparse_categorical_crossentropy"
    )
    fit_class_weights = class_weight_dict if (use_class_weights and not use_focal_loss) else None

    ckpt_path = art_dir / "model.keras"
    t0 = time.perf_counter()

    # Stage A: Frozen backbone head warmup
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss=loss_fn,
        metrics=["accuracy"],
    )
    cb_s1 = [
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5),
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
    ]
    h1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=stage1_epochs,
        class_weight=fit_class_weights,
        callbacks=cb_s1,
        verbose=2,
    )

    # Stage B: Unfreeze top backbone layers (100+), keeping BatchNorm frozen
    model = unfreeze_mobilenet_v2_for_finetuning(model, unfreeze_from_layer=100)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=5e-5),
        loss=loss_fn,
        metrics=["accuracy"],
    )
    cb_s2 = [
        tf.keras.callbacks.ModelCheckpoint(
            str(ckpt_path), monitor="val_loss", save_best_only=True, verbose=0
        ),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6),
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
    ]
    h2 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=stage2_epochs,
        class_weight=fit_class_weights,
        callbacks=cb_s2,
        verbose=2,
    )
    elapsed = time.perf_counter() - t0
    if not ckpt_path.is_file():
        model.save(ckpt_path)

    # Evaluate strictly on val_manifest.csv
    best_model = tf.keras.models.load_model(ckpt_path, compile=False)
    y_val_list, probs_list = [], []
    for x_b, y_b in val_ds:
        y_val_list.append(y_b.numpy())
        probs_list.append(best_model(x_b, training=False).numpy())
    y_val = np.concatenate(y_val_list, axis=0)
    y_probs = np.concatenate(probs_list, axis=0)

    metrics = compute_val_metrics(y_val, y_probs, classes)
    metrics.update(
        {
            "experiment": exp_id,
            "use_class_weights": use_class_weights,
            "use_focal_loss": use_focal_loss,
            "class_weights_train_only": class_weight_dict if (use_class_weights or use_focal_loss) else None,
            "stage1_epochs_run": len(h1.history["loss"]),
            "stage2_epochs_run": len(h2.history["loss"]),
            "train_time_sec": round(elapsed, 2),
            "checkpoint_path": str(ckpt_path.relative_to(PROJECT_ROOT)),
            "model_size_mb": round(ckpt_path.stat().st_size / (1024 * 1024), 2),
        }
    )

    with open(res_dir / "val_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    with open(res_dir / "history.json", "w", encoding="utf-8") as f:
        clean_hist = {
            stage: {k: [float(v) for v in vals] for k, vals in h.items()}
            for stage, h in [("stage1", h1.history), ("stage2", h2.history)]
        }
        json.dump(clean_hist, f, indent=2)

    logger.info(
        "[Track 2] %-28s | val_acc=%.4f | val_macro_f1=%.4f | food_rec=%.4f | %.1fs",
        exp_id,
        metrics["val_accuracy"],
        metrics["val_macro_f1"],
        metrics["food_organics_recall"],
        elapsed,
    )
    return metrics


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser(description="EcoLens AI 2.0 Stage B Experiments")
    parser.add_argument("--track", choices=["1", "2", "all"], default="1")
    parser.add_argument("--exp", choices=["extended", "class_weighted", "focal", "all"], default="all")
    args = parser.parse_args()

    cfg = load_config()
    classes = cfg["dataset"]["classes"]

    if args.track in ("1", "all"):
        run_track1_ablations(classes)

    if args.track in ("2", "all"):
        if args.exp in ("extended", "all"):
            run_track2_experiment("exp_mobilenet_extended", classes, use_class_weights=False, use_focal_loss=False)
        if args.exp in ("class_weighted", "all"):
            run_track2_experiment("exp_mobilenet_class_weighted", classes, use_class_weights=True, use_focal_loss=False)
        if args.exp in ("focal", "all"):
            run_track2_experiment("exp_mobilenet_focal", classes, use_class_weights=False, use_focal_loss=True)


if __name__ == "__main__":
    main()
