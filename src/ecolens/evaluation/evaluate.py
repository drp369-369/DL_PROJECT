"""Controlled Model Evaluation and Comparative Benchmarking Engine for EcoLens AI.

Evaluates both Custom CNN and MobileNetV2 transfer learning models on the exact
same held-out test set (713 samples from test_manifest.csv) under canonical class mapping.

Produces:
- Accuracy, Macro Precision, Macro Recall, Macro F1
- Per-class classification reports (Precision, Recall, F1, Support)
- Confusion matrices and seaborn heatmap visualizations
- Model parameter counts and saved file sizes on disk
- Misclassification analysis identifying key failure modes
- Machine-readable JSON and CSV metric records
"""

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
import tensorflow as tf

from ecolens.models.mobilenet import preprocess_input_mobilenet
from ecolens.training.dataset import create_dataset_from_manifest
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


def load_test_ground_truth(manifest_path: Path) -> Tuple[List[str], np.ndarray, List[str]]:
    """Extract absolute filepaths, ground-truth label indices, and string class names from manifest."""
    df = pd.read_csv(manifest_path)
    root = PROJECT_ROOT
    full_paths = [str((root / p).resolve()) for p in df["filepath"]]
    labels = df["label_idx"].astype(int).to_numpy()
    class_names = df["class_label"].tolist()
    return full_paths, labels, class_names


def run_model_inference_on_manifest(
    model: tf.keras.Model,
    manifest_path: Path,
    preprocess_mode: str = "rescale",
    batch_size: int = 32,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Execute batched inference on test manifest and return raw probabilities, predictions, and true labels."""
    test_ds = create_dataset_from_manifest(
        manifest_path=manifest_path,
        batch_size=batch_size,
        is_training=False,
        preprocess_mode=preprocess_mode,
    )

    y_true_list = []
    y_pred_probs_list = []

    for images, labels in test_ds:
        probs = model.predict_on_batch(images)
        y_pred_probs_list.append(probs)
        y_true_list.append(labels.numpy())

    y_pred_probs = np.concatenate(y_pred_probs_list, axis=0)
    y_pred = np.argmax(y_pred_probs, axis=1)
    y_true = np.concatenate(y_true_list, axis=0)

    return y_pred_probs, y_pred, y_true


def calculate_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str],
) -> Dict[str, Any]:
    """Calculate comprehensive classification metrics adhering to scikit-learn conventions."""
    acc = float(accuracy_score(y_true, y_pred))
    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    p_weighted, r_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )

    per_class_p, per_class_r, per_class_f1, per_class_sup = precision_recall_fscore_support(
        y_true, y_pred, average=None, labels=list(range(len(class_names))), zero_division=0
    )

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))

    report_dict = classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )

    per_class_summary = {}
    for idx, cname in enumerate(class_names):
        per_class_summary[cname] = {
            "class_index": idx,
            "precision": round(float(per_class_p[idx]), 4),
            "recall": round(float(per_class_r[idx]), 4),
            "f1_score": round(float(per_class_f1[idx]), 4),
            "support": int(per_class_sup[idx]),
        }

    # Mathematical consistency verification:
    # Macro F1 MUST strictly equal the unweighted arithmetic mean of per-class F1 scores.
    mean_per_class_f1 = float(np.mean(per_class_f1))
    assert np.isclose(f1_macro, mean_per_class_f1, atol=1e-5), (
        f"Macro F1 ({f1_macro:.6f}) does not match mean of per-class F1 ({mean_per_class_f1:.6f})"
    )

    return {
        "accuracy": round(acc, 4),
        "macro_precision": round(float(p_macro), 4),
        "macro_recall": round(float(r_macro), 4),
        "macro_f1": round(float(f1_macro), 4),
        "weighted_f1": round(float(f1_weighted), 4),
        "total_test_samples": len(y_true),
        "per_class": per_class_summary,
        "confusion_matrix": cm.tolist(),
        "classification_report": report_dict,
    }


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: List[str],
    output_path: Path,
    title: str = "Confusion Matrix",
    cmap: str = "Blues",
) -> None:
    """Render and save annotated confusion matrix heatmap using Matplotlib."""
    fig, ax = plt.subplots(figsize=(9, 8), dpi=300)
    im = ax.imshow(cm, interpolation="nearest", cmap=cmap)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set_title(title, fontsize=12, fontweight="bold", pad=12)
    ax.set_xlabel("Predicted Label", fontsize=10, fontweight="bold")
    ax.set_ylabel("Ground Truth Label", fontsize=10, fontweight="bold")

    tick_marks = np.arange(len(class_names))
    ax.set_xticks(tick_marks)
    ax.set_xticklabels(class_names, rotation=45, ha="right", fontsize=9)
    ax.set_yticks(tick_marks)
    ax.set_yticklabels(class_names, fontsize=9)

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = cm[i, j]
            ax.text(
                j,
                i,
                f"{val:d}",
                ha="center",
                va="center",
                color="white" if val > thresh else "black",
                fontsize=9,
                fontweight="bold" if i == j else "normal",
            )

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    logger.info("Saved confusion matrix plot to: %s", output_path)


def plot_side_by_side_confusion_matrices(
    cm_custom: np.ndarray,
    cm_mobilenet: np.ndarray,
    class_names: List[str],
    output_path: Path,
) -> None:
    """Render side-by-side comparison of Custom CNN and MobileNetV2 confusion matrices."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 8), dpi=300)

    # 1. Custom CNN
    im1 = ax1.imshow(cm_custom, interpolation="nearest", cmap="Blues")
    ax1.set_title("A: Custom CNN Baseline", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Predicted Label", fontsize=10, fontweight="bold")
    ax1.set_ylabel("True Label", fontsize=10, fontweight="bold")
    tick_marks = np.arange(len(class_names))
    ax1.set_xticks(tick_marks)
    ax1.set_xticklabels(class_names, rotation=45, ha="right", fontsize=9)
    ax1.set_yticks(tick_marks)
    ax1.set_yticklabels(class_names, fontsize=9)

    thresh1 = cm_custom.max() / 2.0
    for i in range(cm_custom.shape[0]):
        for j in range(cm_custom.shape[1]):
            val = cm_custom[i, j]
            ax1.text(
                j,
                i,
                f"{val:d}",
                ha="center",
                va="center",
                color="white" if val > thresh1 else "black",
                fontsize=8,
            )

    # 2. MobileNetV2
    im2 = ax2.imshow(cm_mobilenet, interpolation="nearest", cmap="Greens")
    ax2.set_title("B: MobileNetV2 Transfer Learning", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Predicted Label", fontsize=10, fontweight="bold")
    ax2.set_ylabel("True Label", fontsize=10, fontweight="bold")
    ax2.set_xticks(tick_marks)
    ax2.set_xticklabels(class_names, rotation=45, ha="right", fontsize=9)
    ax2.set_yticks(tick_marks)
    ax2.set_yticklabels(class_names, fontsize=9)

    thresh2 = cm_mobilenet.max() / 2.0
    for i in range(cm_mobilenet.shape[0]):
        for j in range(cm_mobilenet.shape[1]):
            val = cm_mobilenet[i, j]
            ax2.text(
                j,
                i,
                f"{val:d}",
                ha="center",
                va="center",
                color="white" if val > thresh2 else "black",
                fontsize=8,
            )

    plt.suptitle("EcoLens AI — Test Confusion Matrix Comparison (Held-Out Test Set, N=713)", fontsize=14, fontweight="bold", y=0.98)
    plt.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    logger.info("Saved comparative confusion matrices to: %s", output_path)


def analyze_misclassifications(
    df_manifest: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_pred_probs: np.ndarray,
    class_names: List[str],
    top_n: int = 10,
) -> List[Dict[str, Any]]:
    """Identify top most confident misclassifications and systematic confusion pairs."""
    errors = []
    for idx in range(len(y_true)):
        true_idx = int(y_true[idx])
        pred_idx = int(y_pred[idx])
        if true_idx != pred_idx:
            conf = float(y_pred_probs[idx, pred_idx])
            errors.append(
                {
                    "filepath": str(df_manifest.iloc[idx]["filepath"]),
                    "filename": str(df_manifest.iloc[idx]["filename"]),
                    "true_label": class_names[true_idx],
                    "predicted_label": class_names[pred_idx],
                    "confidence": round(conf, 4),
                    "true_class_prob": round(float(y_pred_probs[idx, true_idx]), 4),
                }
            )

    # Sort descending by prediction confidence (most severe overconfident errors)
    errors.sort(key=lambda x: x["confidence"], reverse=True)
    return errors[:top_n]


def evaluate_both_models(
    custom_cnn_path: Path,
    mobilenet_path: Path,
    manifest_path: Path,
    output_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Execute rigorous comparative evaluation of Custom CNN and MobileNetV2 on test set."""
    config = load_config()
    classes = config.get("dataset", {}).get("classes", [])
    out_dir = output_dir or RESULTS_METRICS_DIR
    fig_dir = RESULTS_FIGURES_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    df_test = pd.read_csv(manifest_path)

    # 1. Evaluate Custom CNN
    logger.info("Evaluating Model A: Custom CNN Baseline from %s...", custom_cnn_path)
    custom_model = tf.keras.models.load_model(custom_cnn_path)
    custom_size_mb = round(custom_cnn_path.stat().st_size / (1024 * 1024), 2)
    custom_params = int(custom_model.count_params())

    c_probs, c_pred, y_true = run_model_inference_on_manifest(
        model=custom_model,
        manifest_path=manifest_path,
        preprocess_mode="rescale",
    )
    custom_metrics = calculate_metrics(y_true, c_pred, classes)
    custom_metrics["model_size_mb"] = custom_size_mb
    custom_metrics["total_parameters"] = custom_params
    custom_errors = analyze_misclassifications(df_test, y_true, c_pred, c_probs, classes)
    custom_metrics["top_misclassifications"] = custom_errors

    # Save Custom CNN reports
    plot_confusion_matrix(
        np.array(custom_metrics["confusion_matrix"]),
        classes,
        fig_dir / "custom_cnn_confusion_matrix.png",
        title="Custom CNN Baseline — Test Confusion Matrix (N=713)",
        cmap="Blues",
    )
    with open(out_dir / "custom_cnn_test_metrics.json", "w", encoding="utf-8") as f:
        json.dump(custom_metrics, f, indent=2)

    pd.DataFrame(custom_metrics["classification_report"]).transpose().to_csv(
        out_dir / "custom_cnn_classification_report.csv"
    )

    # 2. Evaluate MobileNetV2
    logger.info("Evaluating Model B: MobileNetV2 Transfer Learning from %s...", mobilenet_path)
    mobilenet_model = tf.keras.models.load_model(mobilenet_path)
    mb_size_mb = round(mobilenet_path.stat().st_size / (1024 * 1024), 2)
    mb_params = int(mobilenet_model.count_params())

    m_probs, m_pred, _ = run_model_inference_on_manifest(
        model=mobilenet_model,
        manifest_path=manifest_path,
        preprocess_mode="mobilenet_v2",
    )
    mobilenet_metrics = calculate_metrics(y_true, m_pred, classes)
    mobilenet_metrics["model_size_mb"] = mb_size_mb
    mobilenet_metrics["total_parameters"] = mb_params
    mb_errors = analyze_misclassifications(df_test, y_true, m_pred, m_probs, classes)
    mobilenet_metrics["top_misclassifications"] = mb_errors

    # Save MobileNetV2 reports
    plot_confusion_matrix(
        np.array(mobilenet_metrics["confusion_matrix"]),
        classes,
        fig_dir / "mobilenetv2_confusion_matrix.png",
        title="MobileNetV2 Transfer Learning — Test Confusion Matrix (N=713)",
        cmap="Greens",
    )
    with open(out_dir / "mobilenetv2_test_metrics.json", "w", encoding="utf-8") as f:
        json.dump(mobilenet_metrics, f, indent=2)

    pd.DataFrame(mobilenet_metrics["classification_report"]).transpose().to_csv(
        out_dir / "mobilenetv2_classification_report.csv"
    )

    # Save detailed per-sample predictions for full transparency and reproducibility
    predictions_df = pd.DataFrame({
        "filepath": df_test["filepath"],
        "filename": df_test["filename"],
        "true_label": df_test["class_label"],
        "true_idx": y_true,
        "custom_cnn_pred_idx": c_pred,
        "custom_cnn_pred_label": [classes[i] for i in c_pred],
        "custom_cnn_confidence": np.max(c_probs, axis=1).round(4),
        "mobilenet_pred_idx": m_pred,
        "mobilenet_pred_label": [classes[i] for i in m_pred],
        "mobilenet_confidence": np.max(m_probs, axis=1).round(4),
    })
    predictions_df.to_csv(out_dir / "test_predictions.csv", index=False)
    logger.info("Saved per-sample test predictions to %s", out_dir / "test_predictions.csv")

    # 3. Comparative side-by-side plot
    plot_side_by_side_confusion_matrices(
        np.array(custom_metrics["confusion_matrix"]),
        np.array(mobilenet_metrics["confusion_matrix"]),
        classes,
        fig_dir / "confusion_matrix_comparison.png",
    )

    # 4. Construct comparative summary table
    comparison_records = [
        {
            "Metric": "Test Accuracy",
            "Custom CNN Baseline": f"{custom_metrics['accuracy'] * 100:.2f}%",
            "MobileNetV2 Transfer": f"{mobilenet_metrics['accuracy'] * 100:.2f}%",
            "Delta (Transfer vs Baseline)": f"+{(mobilenet_metrics['accuracy'] - custom_metrics['accuracy']) * 100:.2f}%",
        },
        {
            "Metric": "Macro Precision",
            "Custom CNN Baseline": f"{custom_metrics['macro_precision']:.4f}",
            "MobileNetV2 Transfer": f"{mobilenet_metrics['macro_precision']:.4f}",
            "Delta (Transfer vs Baseline)": f"+{(mobilenet_metrics['macro_precision'] - custom_metrics['macro_precision']):.4f}",
        },
        {
            "Metric": "Macro Recall",
            "Custom CNN Baseline": f"{custom_metrics['macro_recall']:.4f}",
            "MobileNetV2 Transfer": f"{mobilenet_metrics['macro_recall']:.4f}",
            "Delta (Transfer vs Baseline)": f"+{(mobilenet_metrics['macro_recall'] - custom_metrics['macro_recall']):.4f}",
        },
        {
            "Metric": "Macro F1-Score",
            "Custom CNN Baseline": f"{custom_metrics['macro_f1']:.4f}",
            "MobileNetV2 Transfer": f"{mobilenet_metrics['macro_f1']:.4f}",
            "Delta (Transfer vs Baseline)": f"+{(mobilenet_metrics['macro_f1'] - custom_metrics['macro_f1']):.4f}",
        },
        {
            "Metric": "Weighted F1-Score",
            "Custom CNN Baseline": f"{custom_metrics['weighted_f1']:.4f}",
            "MobileNetV2 Transfer": f"{mobilenet_metrics['weighted_f1']:.4f}",
            "Delta (Transfer vs Baseline)": f"+{(mobilenet_metrics['weighted_f1'] - custom_metrics['weighted_f1']):.4f}",
        },
        {
            "Metric": "Parameter Count",
            "Custom CNN Baseline": f"{custom_params:,}",
            "MobileNetV2 Transfer": f"{mb_params:,}",
            "Delta (Transfer vs Baseline)": f"+{mb_params - custom_params:,}",
        },
        {
            "Metric": "Model File Size (MB)",
            "Custom CNN Baseline": f"{custom_size_mb:.2f} MB",
            "MobileNetV2 Transfer": f"{mb_size_mb:.2f} MB",
            "Delta (Transfer vs Baseline)": f"+{mb_size_mb - custom_size_mb:.2f} MB",
        },
    ]

    df_comparison = pd.DataFrame(comparison_records)
    df_comparison.to_csv(out_dir / "model_comparison.csv", index=False)

    comparison_dict = {
        "dataset": "RealWaste Held-Out Test Split",
        "test_samples": len(y_true),
        "comparison_table": comparison_records,
        "custom_cnn": custom_metrics,
        "mobilenet_v2": mobilenet_metrics,
        "evaluation_timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "hardware_environment": {
            "platform": platform.platform(),
            "python": sys.version.split()[0],
            "tensorflow": tf.__version__,
        },
    }

    with open(out_dir / "model_comparison.json", "w", encoding="utf-8") as f:
        json.dump(comparison_dict, f, indent=2)

    logger.info("Saved comparative evaluation results to %s", out_dir / "model_comparison.csv")
    return comparison_dict


def main() -> None:
    """Parse arguments and launch evaluation."""
    setup_logging()
    parser = argparse.ArgumentParser(description="Evaluate EcoLens Models on Held-Out Test Set")
    parser.add_argument("--custom-cnn", type=str, default="artifacts/models/custom_cnn_best.keras")
    parser.add_argument("--mobilenet", type=str, default="artifacts/models/mobilenetv2_best.keras")
    parser.add_argument("--test-manifest", type=str, default="data/manifests/test_manifest.csv")
    args = parser.parse_args()

    evaluate_both_models(
        custom_cnn_path=PROJECT_ROOT / args.custom_cnn,
        mobilenet_path=PROJECT_ROOT / args.mobilenet,
        manifest_path=PROJECT_ROOT / args.test_manifest,
    )


if __name__ == "__main__":
    main()
