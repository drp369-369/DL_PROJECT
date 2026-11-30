"""Confidence Calibration & Uncertainty Quantification for EcoLens AI 2.0 (Stage D).

Implements post-hoc Temperature Scaling fit strictly on validation logits
(never on test data). Computes Negative Log-Likelihood (NLL), Brier Score,
Expected Calibration Error (ECE), and generates Reliability Diagrams.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize
import tensorflow as tf


def extract_logits_and_labels(
    model: tf.keras.Model,
    dataset: tf.data.Dataset,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract pre-softmax logits and integer labels from a Keras model.

    If the final layer uses softmax activation, constructs a sub-model tapping
    the pre-activation input of the final Dense layer, or falls back to
    computing log-probabilities when the layer structure is non-standard.
    """
    last_layer = model.layers[-1]
    use_pre_activation = False
    logit_model: Optional[tf.keras.Model] = None

    if hasattr(last_layer, "activation") and last_layer.activation == tf.keras.activations.softmax:
        # Build temporary logits layer sharing the exact trained weights
        if isinstance(last_layer, tf.keras.layers.Dense):
            weights = last_layer.get_weights()
            penultimate_tensor = last_layer.input
            raw_dense = tf.keras.layers.Dense(
                last_layer.units,
                activation=None,
                use_bias=last_layer.use_bias,
                name="temp_logits_out",
            )(penultimate_tensor)
            logit_model = tf.keras.Model(inputs=model.input, outputs=raw_dense)
            logit_model.layers[-1].set_weights(weights)
            use_pre_activation = True

    y_list, out_list = [], []
    for x_b, y_b in dataset:
        y_list.append(y_b.numpy())
        if use_pre_activation and logit_model is not None:
            out_list.append(logit_model(x_b, training=False).numpy())
        else:
            probs = np.clip(model(x_b, training=False).numpy(), 1e-7, 1.0)
            out_list.append(np.log(probs))

    return np.concatenate(out_list, axis=0), np.concatenate(y_list, axis=0).astype(int)


def softmax_with_temperature(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Apply temperature-scaled softmax: softmax(z / T)."""
    t = max(float(temperature), 1e-4)
    scaled = logits / t
    scaled = scaled - np.max(scaled, axis=1, keepdims=True)
    exp_s = np.exp(scaled)
    return exp_s / np.sum(exp_s, axis=1, keepdims=True)


def compute_nll(probs: np.ndarray, y_true: np.ndarray) -> float:
    """Compute multiclass Negative Log-Likelihood (cross-entropy)."""
    probs_clipped = np.clip(probs, 1e-7, 1.0 - 1e-7)
    n = len(y_true)
    return float(-np.mean(np.log(probs_clipped[np.arange(n), y_true])))


def compute_brier_score(probs: np.ndarray, y_true: np.ndarray) -> float:
    """Compute multiclass Brier Score (mean squared error against one-hot targets)."""
    num_classes = probs.shape[1]
    one_hot = np.eye(num_classes)[y_true]
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


def compute_ece(
    probs: np.ndarray,
    y_true: np.ndarray,
    n_bins: int = 10,
) -> Tuple[float, List[Dict[str, float]]]:
    """Compute Expected Calibration Error (ECE) and per-bin calibration statistics."""
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == y_true).astype(float)

    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bin_stats: List[Dict[str, float]] = []
    n = len(y_true)

    for i in range(n_bins):
        low, high = bin_boundaries[i], bin_boundaries[i + 1]
        if i == 0:
            mask = (confidences >= low) & (confidences <= high)
        else:
            mask = (confidences > low) & (confidences <= high)
        count = int(np.sum(mask))
        if count > 0:
            bin_acc = float(np.mean(accuracies[mask]))
            bin_conf = float(np.mean(confidences[mask]))
            ece += (count / n) * abs(bin_acc - bin_conf)
        else:
            bin_acc = 0.0
            bin_conf = 0.0
        bin_stats.append(
            {
                "bin_low": round(float(low), 2),
                "bin_high": round(float(high), 2),
                "count": count,
                "accuracy": round(bin_acc, 4),
                "confidence": round(bin_conf, 4),
            }
        )
    return float(ece), bin_stats


def fit_temperature(val_logits: np.ndarray, val_labels: np.ndarray) -> float:
    """Fit scalar temperature T > 0 strictly on validation logits by minimizing NLL."""
    def _nll_objective(log_t: np.ndarray) -> float:
        temp = float(np.exp(log_t[0]))
        probs = softmax_with_temperature(val_logits, temp)
        return compute_nll(probs, val_labels)

    res = minimize(_nll_objective, x0=np.array([0.0]), method="BFGS")
    optimal_t = float(np.exp(res.x[0]))
    return max(min(optimal_t, 10.0), 0.1)


def evaluate_calibration(
    logits: np.ndarray,
    labels: np.ndarray,
    temperature: float = 1.0,
    n_bins: int = 10,
) -> Dict[str, Any]:
    """Compute full calibration metrics (NLL, Brier, ECE, accuracy) for a given temperature."""
    probs = softmax_with_temperature(logits, temperature)
    preds = np.argmax(probs, axis=1)
    acc = float(np.mean(preds == labels))
    nll = compute_nll(probs, labels)
    brier = compute_brier_score(probs, labels)
    ece, bin_stats = compute_ece(probs, labels, n_bins=n_bins)
    return {
        "temperature": round(float(temperature), 4),
        "accuracy": round(acc, 4),
        "nll": round(nll, 4),
        "brier_score": round(brier, 4),
        "ece": round(ece, 4),
        "bins": bin_stats,
    }


def analyze_confidence_thresholds(
    probs: np.ndarray,
    labels: np.ndarray,
    thresholds: Tuple[float, ...] = (0.40, 0.50, 0.60, 0.70, 0.80),
) -> List[Dict[str, Any]]:
    """Evaluate accuracy on accepted predictions vs warning rate across thresholds."""
    confidences = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    correct = preds == labels
    rows = []
    for thr in thresholds:
        accepted = confidences >= thr
        n_acc = int(np.sum(accepted))
        n_warn = int(len(labels) - n_acc)
        acc_on_accepted = float(np.mean(correct[accepted])) if n_acc > 0 else 0.0
        acc_on_warned = float(np.mean(correct[~accepted])) if n_warn > 0 else 0.0
        rows.append(
            {
                "threshold": thr,
                "accepted_count": n_acc,
                "warned_count": n_warn,
                "warning_rate": round(n_warn / len(labels), 4),
                "accuracy_when_confident": round(acc_on_accepted, 4),
                "accuracy_when_warned": round(acc_on_warned, 4),
            }
        )
    return rows


def plot_reliability_diagram(
    uncal_stats: Dict[str, Any],
    cal_stats: Dict[str, Any],
    output_path: Path,
) -> None:
    """Save side-by-side Reliability Diagram comparing uncalibrated vs temperature-scaled."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), dpi=300)

    for ax, stats, title in [
        (axes[0], uncal_stats, f"Uncalibrated (T=1.00, ECE={uncal_stats['ece']:.4f})"),
        (axes[1], cal_stats, f"Calibrated (T={cal_stats['temperature']:.2f}, ECE={cal_stats['ece']:.4f})"),
    ]:
        bins = stats["bins"]
        centers = [(b["bin_low"] + b["bin_high"]) / 2.0 for b in bins]
        accs = [b["accuracy"] for b in bins]
        confs = [b["confidence"] for b in bins]

        ax.plot([0, 1], [0, 1], "k--", label="Perfect Calibration")
        ax.bar(centers, accs, width=0.08, alpha=0.75, color="#059669", edgecolor="#064e3b", label="Observed Accuracy")
        ax.plot(centers, confs, "o-", color="#ef4444", linewidth=1.5, markersize=4, label="Mean Confidence")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("Confidence Bin")
        ax.set_ylabel("Accuracy")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend(loc="upper left", fontsize=8)

    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
