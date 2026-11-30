"""Stage C, D, and F Unified Evaluation, Calibration, and TFLite Pipeline for EcoLens AI 2.0.

1. Stage C: Evaluates the validation-selected candidate (`exp_mobilenet_extended`)
   once on the untouched `test_manifest.csv`, preserving all original Phase 3 baselines.
2. Stage D: Fits Temperature Scaling strictly on `val_manifest.csv`, computes
   NLL, Brier Score, ECE, threshold trade-offs, and plots Reliability Diagram.
3. Stage F: Exports TFLite FP32, FP16, Dynamic INT8, and Full-Integer INT8
   (calibrated strictly on `train_manifest.csv`), verifies integer I/O tensors,
   evaluates test accuracy / Macro F1 / Food Organics recall, and benchmarks CPU latency.
"""

import json
import time
from pathlib import Path
from typing import Any, Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
import tensorflow as tf

from ecolens.evaluation.calibration import (
    analyze_confidence_thresholds,
    evaluate_calibration,
    extract_logits_and_labels,
    fit_temperature,
    plot_reliability_diagram,
    softmax_with_temperature,
)
from ecolens.optimization.quantize import (
    convert_to_tflite_dynamic_range,
    convert_to_tflite_float16,
    convert_to_tflite_fp32,
    convert_to_tflite_full_int8,
    evaluate_tflite_on_manifest,
)
from ecolens.training.dataset import create_dataset_from_manifest
from ecolens.utils.config import load_config
from ecolens.utils.logger import get_logger, setup_logging
from ecolens.utils.paths import ARTIFACTS_DIR, DATA_MANIFESTS_DIR, RESULTS_DIR

logger = get_logger(__name__)


def benchmark_tflite_cpu(tflite_path: Path, warmup: int = 10, runs: int = 50, threads: int = 4) -> Dict[str, float]:
    """Benchmark single-image CPU inference latency for a TFLite model."""
    interpreter = tf.lite.Interpreter(model_path=str(tflite_path), num_threads=threads)
    interpreter.allocate_tensors()
    in_det = interpreter.get_input_details()[0]
    out_det = interpreter.get_output_details()[0]
    shape = tuple(in_det["shape"])
    dtype = in_det["dtype"]

    if dtype == np.int8:
        dummy = np.random.randint(-128, 127, size=shape, dtype=np.int8)
    else:
        dummy = np.random.uniform(-1.0, 1.0, size=shape).astype(np.float32)

    for _ in range(warmup):
        interpreter.set_tensor(in_det["index"], dummy)
        interpreter.invoke()
        _ = interpreter.get_tensor(out_det["index"])

    latencies = []
    for _ in range(runs):
        t0 = time.perf_counter()
        interpreter.set_tensor(in_det["index"], dummy)
        interpreter.invoke()
        _ = interpreter.get_tensor(out_det["index"])
        latencies.append((time.perf_counter() - t0) * 1000.0)

    med = float(np.median(latencies))
    return {
        "median_ms": round(med, 2),
        "mean_ms": round(float(np.mean(latencies)), 2),
        "p95_ms": round(float(np.percentile(latencies, 95)), 2),
        "fps": round(1000.0 / med, 2) if med > 0 else 0.0,
    }


def main() -> None:
    setup_logging()
    cfg = load_config()
    classes: List[str] = cfg["dataset"]["classes"]

    exp_id = "exp_mobilenet_extended"
    art_dir = ARTIFACTS_DIR / "experiments" / exp_id
    res_dir = RESULTS_DIR / "experiments" / exp_id
    res_dir.mkdir(parents=True, exist_ok=True)

    model_path = art_dir / "model.keras"
    if not model_path.is_file():
        raise FileNotFoundError(f"Selected candidate model not found at {model_path}")

    logger.info("Loading validation-selected candidate: %s", model_path)
    model = tf.keras.models.load_model(model_path, compile=False)

    train_manifest = DATA_MANIFESTS_DIR / "train_manifest.csv"
    val_manifest = DATA_MANIFESTS_DIR / "val_manifest.csv"
    test_manifest = DATA_MANIFESTS_DIR / "test_manifest.csv"

    val_ds = create_dataset_from_manifest(
        val_manifest, batch_size=32, is_training=False, preprocess_mode="mobilenet_v2"
    )
    test_ds = create_dataset_from_manifest(
        test_manifest, batch_size=32, is_training=False, preprocess_mode="mobilenet_v2"
    )

    # ------------------------------------------------------------------
    # Stage C + D: Extract val & test logits, fit T on val only
    # ------------------------------------------------------------------
    logger.info("Extracting validation logits for Temperature Scaling...")
    val_logits, val_labels = extract_logits_and_labels(model, val_ds)
    optimal_t = fit_temperature(val_logits, val_labels)
    logger.info("Fitted Temperature T* = %.4f (fit strictly on val_manifest.csv)", optimal_t)

    val_uncal = evaluate_calibration(val_logits, val_labels, temperature=1.0)
    val_cal = evaluate_calibration(val_logits, val_labels, temperature=optimal_t)
    val_cal_probs = softmax_with_temperature(val_logits, optimal_t)
    threshold_analysis = analyze_confidence_thresholds(val_cal_probs, val_labels)

    logger.info("Evaluating untouched test_manifest.csv (713 samples)...")
    test_logits, test_labels = extract_logits_and_labels(model, test_ds)
    test_uncal = evaluate_calibration(test_logits, test_labels, temperature=1.0)
    test_cal = evaluate_calibration(test_logits, test_labels, temperature=optimal_t)

    test_probs = softmax_with_temperature(test_logits, 1.0)
    y_pred = np.argmax(test_probs, axis=1)

    acc = float(accuracy_score(test_labels, y_pred))
    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
        test_labels, y_pred, average="macro", zero_division=0
    )
    _, _, f1_weighted, _ = precision_recall_fscore_support(
        test_labels, y_pred, average="weighted", zero_division=0
    )
    p_cls, r_cls, f1_cls, sup_cls = precision_recall_fscore_support(
        test_labels, y_pred, labels=list(range(len(classes))), zero_division=0
    )
    cm = confusion_matrix(test_labels, y_pred, labels=list(range(len(classes))))

    per_class = {
        cls_name: {
            "precision": round(float(p_cls[i]), 4),
            "recall": round(float(r_cls[i]), 4),
            "f1_score": round(float(f1_cls[i]), 4),
            "support": int(sup_cls[i]),
        }
        for i, cls_name in enumerate(classes)
    }

    test_metrics = {
        "model": exp_id,
        "test_samples": int(len(test_labels)),
        "accuracy": round(acc, 4),
        "macro_precision": round(float(p_macro), 4),
        "macro_recall": round(float(r_macro), 4),
        "macro_f1": round(float(f1_macro), 4),
        "weighted_f1": round(float(f1_weighted), 4),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }
    with open(res_dir / "test_metrics.json", "w", encoding="utf-8") as f:
        json.dump(test_metrics, f, indent=2)

    # Plot Confusion Matrix
    fig, ax = plt.subplots(figsize=(10, 8), dpi=300)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Greens", xticklabels=classes, yticklabels=classes, ax=ax)
    ax.set_title(f"EcoLens 2.0 ({exp_id}) Test Confusion Matrix (Acc={acc*100:.2f}%, Macro F1={f1_macro:.4f})")
    ax.set_ylabel("True Label")
    ax.set_xlabel("Predicted Label")
    plt.xticks(rotation=35, ha="right")
    plt.tight_layout()
    plt.savefig(res_dir / "confusion_matrix.png", bbox_inches="tight")
    plt.close(fig)

    # Save Calibration Report & Reliability Diagram
    cal_report = {
        "temperature_fitted_on_val": round(optimal_t, 4),
        "val_uncalibrated": {k: v for k, v in val_uncal.items() if k != "bins"},
        "val_calibrated": {k: v for k, v in val_cal.items() if k != "bins"},
        "test_uncalibrated": {k: v for k, v in test_uncal.items() if k != "bins"},
        "test_calibrated": {k: v for k, v in test_cal.items() if k != "bins"},
        "val_threshold_analysis": threshold_analysis,
    }
    with open(res_dir / "calibration_metrics.json", "w", encoding="utf-8") as f:
        json.dump(cal_report, f, indent=2)
    plot_reliability_diagram(test_uncal, test_cal, res_dir / "reliability_diagram.png")

    logger.info(
        "Test Results: Acc=%.2f%%, Macro F1=%.4f, Food Organics Recall=%.4f | ECE: %.4f -> %.4f (T=%.3f)",
        acc * 100,
        f1_macro,
        per_class["Food Organics"]["recall"],
        test_uncal["ece"],
        test_cal["ece"],
        optimal_t,
    )

    # ------------------------------------------------------------------
    # Stage F: TFLite Conversion (FP32, FP16, Dynamic INT8, Full INT8)
    # ------------------------------------------------------------------
    fp32_path = convert_to_tflite_fp32(model, art_dir / "model_fp32.tflite")
    fp16_path = convert_to_tflite_float16(model, art_dir / "model_fp16.tflite")
    dyn_path = convert_to_tflite_dynamic_range(model, art_dir / "model_dynamic_int8.tflite")
    full_int8_path, full_int8_info = convert_to_tflite_full_int8(
        model, art_dir / "model_full_int8.tflite", train_manifest_path=train_manifest, num_calibration_samples=100
    )

    deployment_rows = [
        {
            "variant": "Keras FP32",
            "file_size_mb": round(model_path.stat().st_size / (1024 * 1024), 2),
            "test_accuracy": round(acc, 4),
            "macro_f1": round(float(f1_macro), 4),
            "food_organics_recall": per_class["Food Organics"]["recall"],
            "median_latency_ms": None,
            "fps": None,
        }
    ]

    for label, p in [
        ("TFLite FP32", fp32_path),
        ("TFLite FP16", fp16_path),
        ("TFLite Dynamic INT8", dyn_path),
        ("TFLite Full INT8", full_int8_path),
    ]:
        ev = evaluate_tflite_on_manifest(p, test_manifest, preprocess_mode="mobilenet_v2")
        bench = benchmark_tflite_cpu(p, warmup=10, runs=50, threads=4)
        # Extract Food Organics recall from evaluate_tflite_on_manifest
        deployment_rows.append(
            {
                "variant": label,
                "file_size_mb": ev["file_size_mb"],
                "test_accuracy": ev["accuracy"],
                "macro_f1": ev["macro_f1"],
                "food_organics_recall": ev.get("food_organics_recall"),
                "median_latency_ms": bench["median_ms"],
                "fps": bench["fps"],
            }
        )

    deploy_payload = {
        "model": exp_id,
        "full_int8_tensor_verification": full_int8_info,
        "variants": deployment_rows,
    }
    with open(res_dir / "deployment_comparison.json", "w", encoding="utf-8") as f:
        json.dump(deploy_payload, f, indent=2)
    pd.DataFrame(deployment_rows).to_csv(res_dir / "deployment_comparison.csv", index=False)
    logger.info("Completed Stage C, D, and F evaluation for %s!", exp_id)


if __name__ == "__main__":
    main()
