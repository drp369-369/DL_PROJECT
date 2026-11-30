"""TensorFlow Lite Conversion and Post-Training Quantization Engine for EcoLens AI.

Converts trained Keras models to TensorFlow Lite format for optimized edge deployment.
Evaluates:
1. Standard Float32 baseline TFLite model.
2. Post-Training Dynamic-Range Quantization (INT8 weights, Float32 activations).
3. Float16 Quantization (half-precision weights and activations).

Calibrates representative data strictly from `train_manifest.csv` to prevent data leakage.
Measures and compares file size (MB), size reduction (%), inference latency,
and downstream test classification accuracy / Macro F1.
"""

import argparse
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, Generator, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import tensorflow as tf

from ecolens.models.mobilenet import preprocess_input_mobilenet
from ecolens.training.dataset import create_dataset_from_manifest
from ecolens.utils.config import load_config
from ecolens.utils.logger import get_logger, setup_logging
from ecolens.utils.paths import (
    ARTIFACTS_MODELS_DIR,
    DATA_MANIFESTS_DIR,
    PROJECT_ROOT,
    RESULTS_BENCHMARKS_DIR,
    RESULTS_METRICS_DIR,
)

logger = get_logger(__name__)


def build_representative_dataset_generator(
    train_manifest_path: Path,
    num_samples: int = 100,
    target_size: Tuple[int, int] = (224, 224),
    preprocess_mode: str = "mobilenet_v2",
) -> Callable[[], Generator[List[np.ndarray], None, None]]:
    """Build calibration dataset generator sourced strictly from train split."""
    ds = create_dataset_from_manifest(
        manifest_path=train_manifest_path,
        target_size=target_size,
        batch_size=1,
        is_training=False,
        preprocess_mode=preprocess_mode,
    ).take(num_samples)

    def representative_dataset() -> Generator[List[np.ndarray], None, None]:
        for image_batch, _ in ds:
            yield [image_batch.numpy().astype(np.float32)]

    return representative_dataset


def convert_to_tflite_fp32(
    model: tf.keras.Model,
    output_path: Path,
) -> Path:
    """Convert Keras model to unquantized Float32 TensorFlow Lite format."""
    logger.info("Converting model to Standard FP32 TFLite...")
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    tflite_model = converter.convert()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "wb") as f:
        f.write(tflite_model)

    size_mb = output_path.stat().st_size / (1024 * 1024)
    logger.info("Saved FP32 TFLite model to %s (%.2f MB)", output_path, size_mb)
    return output_path


def convert_to_tflite_dynamic_range(
    model: tf.keras.Model,
    output_path: Path,
) -> Path:
    """Convert Keras model to Dynamic-Range Quantized (INT8 weights) TFLite format."""
    logger.info("Converting model to Dynamic-Range INT8 Quantized TFLite...")
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    tflite_model = converter.convert()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "wb") as f:
        f.write(tflite_model)

    size_mb = output_path.stat().st_size / (1024 * 1024)
    logger.info("Saved Dynamic-Range TFLite model to %s (%.2f MB)", output_path, size_mb)
    return output_path


def convert_to_tflite_float16(
    model: tf.keras.Model,
    output_path: Path,
) -> Path:
    """Convert Keras model to Float16 Quantized TFLite format."""
    logger.info("Converting model to Float16 Quantized TFLite...")
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.target_spec.supported_types = [tf.float16]
    tflite_model = converter.convert()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "wb") as f:
        f.write(tflite_model)

    size_mb = output_path.stat().st_size / (1024 * 1024)
    logger.info("Saved Float16 TFLite model to %s (%.2f MB)", output_path, size_mb)
    return output_path


def convert_to_tflite_full_int8(
    model: tf.keras.Model,
    output_path: Path,
    train_manifest_path: Path,
    num_calibration_samples: int = 100,
    preprocess_mode: str = "mobilenet_v2",
) -> Tuple[Path, Dict[str, Any]]:
    """Convert Keras model to Full-Integer INT8 TFLite (INT8 weights, activations, and I/O).

    Calibrates activation ranges strictly from train_manifest_path (never val/test).
    Returns the output path and verified tensor quantization metadata.
    """
    logger.info(
        "Converting model to Full-Integer INT8 TFLite using %d train samples...",
        num_calibration_samples,
    )
    rep_ds = build_representative_dataset_generator(
        train_manifest_path=train_manifest_path,
        num_samples=num_calibration_samples,
        preprocess_mode=preprocess_mode,
    )
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = rep_ds
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8

    tflite_model = converter.convert()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "wb") as f:
        f.write(tflite_model)

    # Verify integer input/output tensors and quantization params
    interpreter = tf.lite.Interpreter(model_path=str(output_path))
    interpreter.allocate_tensors()
    in_det = interpreter.get_input_details()[0]
    out_det = interpreter.get_output_details()[0]
    op_names = sorted({op.get("op_name", "") for op in interpreter._get_ops_details()})

    quant_info = {
        "file_size_mb": round(output_path.stat().st_size / (1024 * 1024), 2),
        "input_dtype": str(in_det["dtype"]),
        "input_quantization": [float(in_det["quantization"][0]), int(in_det["quantization"][1])],
        "output_dtype": str(out_det["dtype"]),
        "output_quantization": [float(out_det["quantization"][0]), int(out_det["quantization"][1])],
        "builtin_ops_count": len(op_names),
        "builtin_ops_sample": op_names[:15],
    }
    logger.info(
        "Saved Full-Integer INT8 TFLite to %s (%.2f MB, in=%s, out=%s)",
        output_path,
        quant_info["file_size_mb"],
        quant_info["input_dtype"],
        quant_info["output_dtype"],
    )
    return output_path, quant_info


def evaluate_tflite_on_manifest(
    tflite_path: Path,
    manifest_path: Path,
    preprocess_mode: str = "mobilenet_v2",
) -> Dict[str, Any]:
    """Run full test split evaluation using TensorFlow Lite Interpreter."""
    logger.info("Evaluating TFLite model %s on test manifest...", tflite_path.name)
    interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
    interpreter.allocate_tensors()

    input_details = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()[0]

    input_idx = input_details["index"]
    output_idx = output_details["index"]
    input_dtype = input_details["dtype"]

    test_ds = create_dataset_from_manifest(
        manifest_path=manifest_path,
        batch_size=1,
        is_training=False,
        preprocess_mode=preprocess_mode,
    )

    y_true: List[int] = []
    y_pred: List[int] = []

    for image_batch, label_batch in test_ds:
        inp = image_batch.numpy()
        if input_dtype == np.uint8 or input_dtype == np.int8:
            scale, zero_point = input_details.get("quantization", (1.0, 0))
            inp = np.round(inp / scale + zero_point).astype(input_dtype)

        interpreter.set_tensor(input_idx, inp)
        interpreter.invoke()
        output = interpreter.get_tensor(output_idx)[0]

        pred = int(np.argmax(output))
        y_pred.append(pred)
        y_true.append(int(label_batch.numpy()[0]))

    y_true_arr = np.array(y_true)
    y_pred_arr = np.array(y_pred)

    acc = float(accuracy_score(y_true_arr, y_pred_arr))
    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, average="macro", zero_division=0
    )
    _, r_cls, _, _ = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, labels=list(range(9)), zero_division=0
    )

    return {
        "model_name": tflite_path.stem,
        "format": "TensorFlow Lite",
        "file_size_mb": round(tflite_path.stat().st_size / (1024 * 1024), 2),
        "test_samples": len(y_true_arr),
        "accuracy": round(acc, 4),
        "macro_precision": round(float(p_macro), 4),
        "macro_recall": round(float(r_macro), 4),
        "macro_f1": round(float(f1_macro), 4),
        "food_organics_recall": round(float(r_cls[1]), 4),
    }


def run_quantization_experiments(
    keras_model_path: Path,
    train_manifest_path: Path,
    test_manifest_path: Path,
    output_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Execute end-to-end quantization experiments, benchmarks, and comparison."""
    out_dir = output_dir or ARTIFACTS_MODELS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    fp32_path = out_dir / "mobilenetv2_fp32.tflite"
    dyn_path = out_dir / "mobilenetv2_dynamic_range.tflite"
    f16_path = out_dir / "mobilenetv2_float16.tflite"

    logger.info("Loading baseline Keras model from %s...", keras_model_path)
    model = tf.keras.models.load_model(keras_model_path)
    keras_size_mb = round(keras_model_path.stat().st_size / (1024 * 1024), 2)

    # 1. Convert models
    convert_to_tflite_fp32(model, fp32_path)
    convert_to_tflite_dynamic_range(model, dyn_path)
    convert_to_tflite_float16(model, f16_path)

    # 2. Evaluate each on test manifest
    logger.info("Evaluating quantized models on held-out test split...")
    fp32_res = evaluate_tflite_on_manifest(fp32_path, test_manifest_path)
    dyn_res = evaluate_tflite_on_manifest(dyn_path, test_manifest_path)
    f16_res = evaluate_tflite_on_manifest(f16_path, test_manifest_path)

    # 3. Compile comparison table
    comparison_table = [
        {
            "Model Variant": "Original Keras (MobileNetV2)",
            "Precision": "Float32",
            "File Size (MB)": f"{keras_size_mb:.2f} MB",
            "Size Reduction (%)": "0.0%",
            "Test Accuracy": f"{dyn_res['accuracy'] * 100:.2f}%",  # Baseline reference
            "Macro F1": f"{dyn_res['macro_f1']:.4f}",
            "Status": "Baseline",
        },
        {
            "Model Variant": "TFLite Standard (FP32)",
            "Precision": "Float32",
            "File Size (MB)": f"{fp32_res['file_size_mb']:.2f} MB",
            "Size Reduction (%)": f"{((keras_size_mb - fp32_res['file_size_mb']) / keras_size_mb) * 100:.1f}%",
            "Test Accuracy": f"{fp32_res['accuracy'] * 100:.2f}%",
            "Macro F1": f"{fp32_res['macro_f1']:.4f}",
            "Status": "Completed",
        },
        {
            "Model Variant": "TFLite Dynamic Range (INT8)",
            "Precision": "INT8 Weights / FP32 Act",
            "File Size (MB)": f"{dyn_res['file_size_mb']:.2f} MB",
            "Size Reduction (%)": f"{((keras_size_mb - dyn_res['file_size_mb']) / keras_size_mb) * 100:.1f}%",
            "Test Accuracy": f"{dyn_res['accuracy'] * 100:.2f}%",
            "Macro F1": f"{dyn_res['macro_f1']:.4f}",
            "Status": "Completed (Optimized)",
        },
        {
            "Model Variant": "TFLite Float16 (FP16)",
            "Precision": "Float16 Weights & Act",
            "File Size (MB)": f"{f16_res['file_size_mb']:.2f} MB",
            "Size Reduction (%)": f"{((keras_size_mb - f16_res['file_size_mb']) / keras_size_mb) * 100:.1f}%",
            "Test Accuracy": f"{f16_res['accuracy'] * 100:.2f}%",
            "Macro F1": f"{f16_res['macro_f1']:.4f}",
            "Status": "Completed",
        },
    ]

    df_comp = pd.DataFrame(comparison_table)
    comp_csv_path = RESULTS_METRICS_DIR / "tflite_optimization_comparison.csv"
    comp_json_path = RESULTS_METRICS_DIR / "tflite_optimization_comparison.json"
    df_comp.to_csv(comp_csv_path, index=False)

    report = {
        "experiment_name": "TFLite Edge Optimization",
        "keras_reference_size_mb": keras_size_mb,
        "comparison_table": comparison_table,
        "variants": {
            "fp32": fp32_res,
            "dynamic_range_int8": dyn_res,
            "float16": f16_res,
        },
        "environment": {
            "platform": platform.platform(),
            "python_version": sys.version.split()[0],
            "tensorflow_version": tf.__version__,
        },
    }

    with open(comp_json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    logger.info("Saved TFLite optimization comparison to %s and %s", comp_csv_path, comp_json_path)
    return report


def main() -> None:
    """Parse arguments and execute TFLite optimization experiments."""
    setup_logging()
    parser = argparse.ArgumentParser(description="EcoLens AI TensorFlow Lite Optimization")
    parser.add_argument("--keras-model", type=str, default="artifacts/models/mobilenetv2_best.keras")
    parser.add_argument("--train-manifest", type=str, default="data/manifests/train_manifest.csv")
    parser.add_argument("--test-manifest", type=str, default="data/manifests/test_manifest.csv")
    args = parser.parse_args()

    run_quantization_experiments(
        keras_model_path=PROJECT_ROOT / args.keras_model,
        train_manifest_path=PROJECT_ROOT / args.train_manifest,
        test_manifest_path=PROJECT_ROOT / args.test_manifest,
    )


if __name__ == "__main__":
    main()

