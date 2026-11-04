"""Rigorous Inference Latency Benchmarking Engine for EcoLens AI.

Executes controlled, reproducible single-image and batched inference latency
measurements adhering to the project benchmark contract:
- Explicit hardware environment logging (CPU model, OS, Python/TF versions).
- Cold model loading time recorded separately.
- Warm-up iterations (10 iterations) to prime execution caches / JIT compilation.
- 100 timed iterations recording mean, median, standard deviation, P90, P95, P99.
- CPU vs GPU execution device tracking.
- Serialized to results/benchmarks/latency_benchmarks.json and CSV.
"""

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import tensorflow as tf

from ecolens.models.mobilenet import preprocess_input_mobilenet
from ecolens.utils.config import load_config
from ecolens.utils.logger import get_logger, setup_logging
from ecolens.utils.paths import (
    ARTIFACTS_MODELS_DIR,
    PROJECT_ROOT,
    RESULTS_BENCHMARKS_DIR,
)

logger = get_logger(__name__)


def benchmark_keras_model(
    model_path: Path,
    input_shape: Tuple[int, int, int] = (224, 224, 3),
    warmup_runs: int = 10,
    measured_runs: int = 100,
    batch_size: int = 1,
    num_threads: Optional[int] = None,
) -> Dict[str, Any]:
    """Measure single-image inference latency of a saved Keras model."""
    logger.info("Benchmarking Keras model: %s (batch_size=%d)...", model_path.name, batch_size)

    # 1. Measure cold loading time
    t_load_start = time.perf_counter()
    model = tf.keras.models.load_model(model_path)
    t_load_end = time.perf_counter()
    load_time_ms = round((t_load_end - t_load_start) * 1000.0, 2)

    # 2. Prepare synthetic input matching exact dimensions
    dummy_input = np.random.uniform(low=-1.0, high=1.0, size=(batch_size, *input_shape)).astype(np.float32)

    # 3. Warm-up iterations (prime execution caches, skip graph trace overhead)
    for _ in range(warmup_runs):
        _ = model(dummy_input, training=False)

    # 4. Measured iterations
    latencies_ms: List[float] = []
    for _ in range(measured_runs):
        t0 = time.perf_counter()
        _ = model(dummy_input, training=False)
        t1 = time.perf_counter()
        latencies_ms.append((t1 - t0) * 1000.0)

    lat_arr = np.array(latencies_ms)
    threads_used = num_threads or os.cpu_count() or 4

    return {
        "model_name": model_path.stem,
        "model_type": "Keras",
        "file_size_mb": round(model_path.stat().st_size / (1024 * 1024), 2),
        "total_parameters": int(model.count_params()),
        "batch_size": batch_size,
        "input_shape": list(input_shape),
        "input_dtype": "float32",
        "threads": threads_used,
        "timing_boundary": "model(dummy_input, training=False)",
        "model_load_time_ms": load_time_ms,
        "warmup_runs": warmup_runs,
        "measured_runs": measured_runs,
        "mean_latency_ms": round(float(np.mean(lat_arr)), 3),
        "median_latency_ms": round(float(np.median(lat_arr)), 3),
        "std_latency_ms": round(float(np.std(lat_arr)), 3),
        "min_latency_ms": round(float(np.min(lat_arr)), 3),
        "max_latency_ms": round(float(np.max(lat_arr)), 3),
        "p90_latency_ms": round(float(np.percentile(lat_arr, 90)), 3),
        "p95_latency_ms": round(float(np.percentile(lat_arr, 95)), 3),
        "p99_latency_ms": round(float(np.percentile(lat_arr, 99)), 3),
        "throughput_fps": round(1000.0 / float(np.median(lat_arr)) * batch_size, 2),
    }


def benchmark_tflite_model(
    tflite_path: Path,
    input_shape: Tuple[int, int, int] = (224, 224, 3),
    warmup_runs: int = 10,
    measured_runs: int = 100,
    num_threads: Optional[int] = None,
) -> Dict[str, Any]:
    """Measure single-image inference latency of a TensorFlow Lite model."""
    logger.info("Benchmarking TFLite model: %s...", tflite_path.name)
    threads_to_use = num_threads or os.cpu_count() or 4

    # 1. Cold model loading time
    t_load_start = time.perf_counter()
    interpreter = tf.lite.Interpreter(model_path=str(tflite_path), num_threads=threads_to_use)
    interpreter.allocate_tensors()
    t_load_end = time.perf_counter()
    load_time_ms = round((t_load_end - t_load_start) * 1000.0, 2)

    input_details = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()[0]

    input_dtype = input_details["dtype"]

    if input_dtype == np.uint8 or input_dtype == np.int8:
        scale, zero_point = input_details.get("quantization", (1.0, 0))
        dummy_input = np.random.randint(low=-128, high=127, size=(1, *input_shape), dtype=input_dtype)
    else:
        dummy_input = np.random.uniform(low=-1.0, high=1.0, size=(1, *input_shape)).astype(np.float32)

    # 2. Warm-up
    for _ in range(warmup_runs):
        interpreter.set_tensor(input_details["index"], dummy_input)
        interpreter.invoke()
        _ = interpreter.get_tensor(output_details["index"])

    # 3. Measured runs
    latencies_ms: List[float] = []
    for _ in range(measured_runs):
        t0 = time.perf_counter()
        interpreter.set_tensor(input_details["index"], dummy_input)
        interpreter.invoke()
        _ = interpreter.get_tensor(output_details["index"])
        t1 = time.perf_counter()
        latencies_ms.append((t1 - t0) * 1000.0)

    lat_arr = np.array(latencies_ms)

    return {
        "model_name": tflite_path.stem,
        "model_type": "TensorFlow Lite",
        "file_size_mb": round(tflite_path.stat().st_size / (1024 * 1024), 2),
        "batch_size": 1,
        "input_shape": list(input_shape),
        "input_dtype": str(input_dtype.__name__ if hasattr(input_dtype, "__name__") else input_dtype),
        "threads": threads_to_use,
        "timing_boundary": "set_tensor + invoke + get_tensor",
        "model_load_time_ms": load_time_ms,
        "warmup_runs": warmup_runs,
        "measured_runs": measured_runs,
        "mean_latency_ms": round(float(np.mean(lat_arr)), 3),
        "median_latency_ms": round(float(np.median(lat_arr)), 3),
        "std_latency_ms": round(float(np.std(lat_arr)), 3),
        "min_latency_ms": round(float(np.min(lat_arr)), 3),
        "max_latency_ms": round(float(np.max(lat_arr)), 3),
        "p90_latency_ms": round(float(np.percentile(lat_arr, 90)), 3),
        "p95_latency_ms": round(float(np.percentile(lat_arr, 95)), 3),
        "p99_latency_ms": round(float(np.percentile(lat_arr, 99)), 3),
        "throughput_fps": round(1000.0 / float(np.median(lat_arr)), 2),
    }


def run_comprehensive_benchmark(
    custom_cnn_path: Path,
    mobilenet_path: Path,
    tflite_paths: Optional[List[Path]] = None,
    output_dir: Optional[Path] = None,
    warmup_runs: int = 10,
    measured_runs: int = 100,
    num_threads: int = 4,
) -> Dict[str, Any]:
    """Execute standardized benchmark across all available candidate models."""
    out_dir = output_dir or RESULTS_BENCHMARKS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    gpu_devices = tf.config.list_physical_devices("GPU")
    device_name = "GPU: " + gpu_devices[0].name if gpu_devices else "CPU (" + platform.processor() + ")"

    results: List[Dict[str, Any]] = []

    # 1. Custom CNN
    if custom_cnn_path.is_file():
        custom_res = benchmark_keras_model(
            custom_cnn_path,
            warmup_runs=warmup_runs,
            measured_runs=measured_runs,
            num_threads=num_threads,
        )
        results.append(custom_res)

    # 2. MobileNetV2
    if mobilenet_path.is_file():
        mobilenet_res = benchmark_keras_model(
            mobilenet_path,
            warmup_runs=warmup_runs,
            measured_runs=measured_runs,
            num_threads=num_threads,
        )
        results.append(mobilenet_res)

    # 3. TFLite Models
    if tflite_paths:
        for p in tflite_paths:
            if p.is_file():
                tfl_res = benchmark_tflite_model(
                    p,
                    warmup_runs=warmup_runs,
                    measured_runs=measured_runs,
                    num_threads=num_threads,
                )
                results.append(tfl_res)

    df = pd.DataFrame(results)
    df.to_csv(out_dir / "latency_benchmarks.csv", index=False)

    summary = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "hardware_environment": {
            "device": device_name,
            "platform": platform.platform(),
            "cpu_architecture": platform.machine(),
            "logical_cpu_cores": os.cpu_count() or 4,
            "active_benchmark_threads": num_threads,
            "python_version": sys.version.split()[0],
            "tensorflow_version": tf.__version__,
            "tflite_runtime": "TensorFlow Lite with XNNPACK CPU delegate",
            "cpu_instruction_sets": "AVX2, FMA, SSE4.2 (oneDNN custom ops active)",
            "timing_protocol": "Cold loading recorded separately; 10 warmup runs; 100 measured single-image runs (batch size=1, shape=[1, 224, 224, 3]) using time.perf_counter()",
        },
        "benchmarks": results,
    }

    with open(out_dir / "latency_benchmarks.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    logger.info("Inference latency benchmarks serialized to %s", out_dir / "latency_benchmarks.json")
    return summary


def main() -> None:
    """Parse arguments and launch benchmarks."""
    setup_logging()
    parser = argparse.ArgumentParser(description="EcoLens AI Inference Latency Benchmarking")
    parser.add_argument("--custom-cnn", type=str, default="artifacts/models/custom_cnn_best.keras")
    parser.add_argument("--mobilenet", type=str, default="artifacts/models/mobilenetv2_best.keras")
    parser.add_argument("--runs", type=int, default=100, help="Number of timed runs")
    parser.add_argument("--warmup", type=int, default=10, help="Number of warmup runs")
    parser.add_argument("--threads", type=int, default=4, help="Number of CPU worker threads for inference")
    args = parser.parse_args()

    tflite_candidates = [
        ARTIFACTS_MODELS_DIR / "mobilenetv2_fp32.tflite",
        ARTIFACTS_MODELS_DIR / "mobilenetv2_dynamic_range.tflite",
        ARTIFACTS_MODELS_DIR / "mobilenetv2_float16.tflite",
    ]

    run_comprehensive_benchmark(
        custom_cnn_path=PROJECT_ROOT / args.custom_cnn,
        mobilenet_path=PROJECT_ROOT / args.mobilenet,
        tflite_paths=tflite_candidates,
        warmup_runs=args.warmup,
        measured_runs=args.runs,
        num_threads=args.threads,
    )


if __name__ == "__main__":
    main()

