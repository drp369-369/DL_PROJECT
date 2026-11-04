"""Visualization Utilities for EcoLens AI Streamlit Application.

Provides elevated Matplotlib and Seaborn plotting helpers for classification probabilities,
Grad-CAM 3-panel visual explanations, and comparative evaluation figures with
modern typography, rounded edges, and accessible environmental palettes.
"""

from typing import Any, Dict, List, Optional, Tuple

import matplotlib.cm as cm
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns


# High-end environmental color tokens
COLOR_ACCENT_PRIMARY = "#059669"    # Emerald 600
COLOR_ACCENT_SECONDARY = "#34d399"  # Mint 400
COLOR_MUTED_BAR = "#e2e8f0"         # Slate 200
COLOR_TEXT_PRIMARY = "#0f172a"      # Slate 900
COLOR_TEXT_MUTED = "#64748b"        # Slate 500
COLOR_GRID = "#f1f5f9"              # Slate 100


def plot_top_k_horizontal(
    top_k_list: List[Dict[str, Any]],
    figsize: Tuple[float, float] = (6.5, 2.6),
) -> plt.Figure:
    """Create a sleek horizontal bar chart displaying top-k predictions with rounded visual appeal."""
    labels = [item["class_label"] for item in reversed(top_k_list)]
    confidences = [item["confidence"] * 100 for item in reversed(top_k_list)]
    ranks = [item["rank"] for item in reversed(top_k_list)]

    colors = [
        COLOR_ACCENT_PRIMARY if rank == 1 else "#10b981" if rank == 2 else COLOR_ACCENT_SECONDARY
        for rank in ranks
    ]

    fig, ax = plt.subplots(figsize=figsize, facecolor="#ffffff")
    ax.set_facecolor("#ffffff")

    bars = ax.barh(labels, confidences, color=colors, height=0.52, edgecolor="none")

    ax.set_xlim(0, 110)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color(COLOR_MUTED_BAR)
    ax.spines["bottom"].set_linewidth(1.0)

    ax.xaxis.grid(True, linestyle="--", alpha=0.5, color=COLOR_MUTED_BAR)
    ax.set_axisbelow(True)

    ax.tick_params(axis="y", labelsize=9.5, labelcolor=COLOR_TEXT_PRIMARY, length=0)
    ax.tick_params(axis="x", labelsize=8.5, labelcolor=COLOR_TEXT_MUTED)
    ax.set_xlabel("Confidence Probability (%)", fontsize=8.5, fontweight="600", color=COLOR_TEXT_MUTED, labelpad=6)

    max_conf = max(confidences) if confidences else 1.0
    for bar, conf in zip(bars, confidences):
        is_top = (conf == max_conf)
        ax.text(
            conf + 1.8,
            bar.get_y() + bar.get_height() / 2,
            f"{conf:.1f}%",
            va="center",
            ha="left",
            fontsize=9,
            fontweight="bold" if is_top else "600",
            color=COLOR_ACCENT_PRIMARY if is_top else COLOR_TEXT_MUTED,
        )

    plt.tight_layout()
    return fig


def plot_all_class_probabilities(
    all_probs: Dict[str, float],
    predicted_class: str,
    figsize: Tuple[float, float] = (8.5, 4.0),
) -> plt.Figure:
    """Plot full 9-class probability distribution with clean modern aesthetics."""
    classes = list(all_probs.keys())
    values = [all_probs[c] * 100 for c in classes]

    colors = [
        COLOR_ACCENT_PRIMARY if c == predicted_class else COLOR_MUTED_BAR
        for c in classes
    ]

    fig, ax = plt.subplots(figsize=figsize, facecolor="#ffffff")
    ax.set_facecolor("#ffffff")

    bars = ax.bar(classes, values, color=colors, width=0.58, edgecolor="none")

    max_val = max(values) if values else 1.0
    ax.set_ylim(0, max(max_val * 1.18, 12))
    ax.set_ylabel("Predicted Probability (%)", fontsize=9.5, fontweight="600", color=COLOR_TEXT_MUTED, labelpad=8)
    
    ax.set_xticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=32, ha="right", fontsize=9, fontweight="500", color=COLOR_TEXT_PRIMARY)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color(COLOR_MUTED_BAR)

    ax.yaxis.grid(True, linestyle="--", alpha=0.6, color=COLOR_MUTED_BAR)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)

    for bar, val, cls in zip(bars, values, classes):
        if val >= 1.0:
            is_pred = (cls == predicted_class)
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + (max_val * 0.025),
                f"{val:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8,
                fontweight="bold" if is_pred else "500",
                color=COLOR_ACCENT_PRIMARY if is_pred else COLOR_TEXT_MUTED,
            )

    plt.tight_layout()
    return fig


def plot_gradcam_triptych(
    original_rgb: np.ndarray,
    heatmap: np.ndarray,
    overlay: np.ndarray,
    predicted_label: str,
    confidence: float,
    layer_name: str,
    figsize: Tuple[float, float] = (10.5, 3.6),
) -> plt.Figure:
    """Render an elegant 3-panel Grad-CAM visualization with clean studio framing."""
    fig, axes = plt.subplots(1, 3, figsize=figsize, facecolor="#ffffff")

    # 1. Original Image
    axes[0].imshow(original_rgb)
    axes[0].set_title("Input Image (224×224)", fontsize=10.5, fontweight="700", color=COLOR_TEXT_PRIMARY, pad=8)
    axes[0].axis("off")

    # 2. Grad-CAM Activation Heatmap
    im_hm = axes[1].imshow(heatmap, cmap="jet", vmin=0.0, vmax=1.0)
    axes[1].set_title(f"Grad-CAM Heatmap\n(Layer: {layer_name})", fontsize=10.5, fontweight="700", color=COLOR_TEXT_PRIMARY, pad=8)
    axes[1].axis("off")
    cbar = fig.colorbar(im_hm, ax=axes[1], fraction=0.046, pad=0.04)
    cbar.outline.set_visible(False)
    cbar.ax.tick_params(labelsize=8, colors=COLOR_TEXT_MUTED)

    # 3. Superimposed Overlay
    axes[2].imshow(overlay)
    axes[2].set_title(
        f"Attribution Overlay\n{predicted_label} ({confidence * 100:.1f}%)",
        fontsize=10.5,
        fontweight="700",
        color=COLOR_ACCENT_PRIMARY,
        pad=8,
    )
    axes[2].axis("off")

    plt.tight_layout()
    return fig


def plot_confusion_matrix_seaborn(
    confusion_mat: List[List[int]],
    class_labels: List[str],
    figsize: Tuple[float, float] = (8.5, 7.0),
    title: str = "Normalized Confusion Matrix",
) -> plt.Figure:
    """Render a clean, modern normalized confusion matrix heatmap."""
    cm_arr = np.array(confusion_mat)
    row_sums = cm_arr.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    norm_cm = cm_arr.astype(float) / row_sums

    fig, ax = plt.subplots(figsize=figsize, facecolor="#ffffff")
    ax.set_facecolor("#ffffff")

    cmap = sns.light_palette("#059669", as_cmap=True)

    sns.heatmap(
        norm_cm,
        annot=True,
        fmt=".1%",
        cmap=cmap,
        xticklabels=class_labels,
        yticklabels=class_labels,
        cbar=True,
        ax=ax,
        linewidths=1.0,
        linecolor="#ffffff",
        annot_kws={"size": 8.5, "weight": "600"},
        cbar_kws={"shrink": 0.8},
    )
    ax.set_title(title, fontsize=12, fontweight="800", color=COLOR_TEXT_PRIMARY, pad=14)
    ax.set_xlabel("Predicted Waste Class", fontsize=10, fontweight="700", color=COLOR_TEXT_PRIMARY, labelpad=8)
    ax.set_ylabel("True Ground Truth Class", fontsize=10, fontweight="700", color=COLOR_TEXT_PRIMARY, labelpad=8)
    plt.xticks(rotation=36, ha="right", fontsize=9, color=COLOR_TEXT_PRIMARY)
    plt.yticks(rotation=0, fontsize=9, color=COLOR_TEXT_PRIMARY)
    plt.tight_layout()
    return fig
