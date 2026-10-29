"""Exploratory Data Analysis (EDA) visualizer and statistical profiler for EcoLens AI.

Generates publication-quality charts and metrics from audited dataset records:
- Class distribution with exact counts and percentages
- Representative 3x3 image grid across all 9 classes
- Image dimension distribution (pixel widths and heights)
- RGB color channel intensity profiles
- Class imbalance metrics and duplicate/corruption summaries
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from ecolens.utils.config import load_config
from ecolens.utils.logger import get_logger, setup_logging
from ecolens.utils.paths import (
    DATA_MANIFESTS_DIR,
    DATA_RAW_DIR,
    PROJECT_ROOT,
    RESULTS_FIGURES_DIR,
    RESULTS_METRICS_DIR,
)

logger = get_logger(__name__)

# Aesthetic Matplotlib style defaults
plt.rcParams["font.sans-serif"] = "DejaVu Sans"
plt.rcParams["axes.edgecolor"] = "#cccccc"
plt.rcParams["axes.linewidth"] = 0.8


def plot_class_distribution(
    inventory_df: pd.DataFrame,
    output_path: Path,
    palette: Optional[List[str]] = None,
) -> None:
    """Generate bar chart of class frequencies with exact sample counts and percentages."""
    valid_df = inventory_df[inventory_df["is_valid"]]
    counts = valid_df["class_label"].value_counts().sort_values(ascending=False)
    total = len(valid_df)

    fig, ax = plt.subplots(figsize=(10, 5.5), dpi=300)
    colors = palette or [
        "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
        "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22"
    ]

    bars = ax.bar(counts.index, counts.values, color=colors[:len(counts)], width=0.65, edgecolor="#333333", linewidth=0.7)

    for bar in bars:
        h = bar.get_height()
        pct = (h / total * 100) if total > 0 else 0
        ax.annotate(
            f"{int(h)}\n({pct:.1f}%)",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
            color="#222222",
        )

    ax.set_title("RealWaste Dataset — Class Distribution (Total Valid: " + str(total) + ")", fontsize=13, fontweight="bold", pad=15)
    ax.set_xlabel("Waste Material Category", fontsize=11, labelpad=10)
    ax.set_ylabel("Number of Images", fontsize=11, labelpad=10)
    ax.set_ylim(0, max(counts.values) * 1.18)
    plt.xticks(rotation=25, ha="right", fontsize=9.5)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    logger.info("Saved class distribution plot to: %s", output_path)


def plot_dimension_distribution(inventory_df: pd.DataFrame, output_path: Path) -> None:
    """Plot resolution distribution (widths and heights in pixels)."""
    valid_df = inventory_df[inventory_df["is_valid"]].copy()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5), dpi=300)

    ax1.hist(valid_df["width"], bins=20, color="#2b5c8f", edgecolor="#111111", alpha=0.85)
    ax1.set_title("Image Width Distribution", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Width (pixels)", fontsize=10)
    ax1.set_ylabel("Frequency", fontsize=10)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)

    ax2.hist(valid_df["height"], bins=20, color="#28835c", edgecolor="#111111", alpha=0.85)
    ax2.set_title("Image Height Distribution", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Height (pixels)", fontsize=10)
    ax2.set_ylabel("Frequency", fontsize=10)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)

    plt.suptitle("RealWaste Image Dimensionality Audit", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    logger.info("Saved dimension distribution plot to: %s", output_path)


def plot_representative_grid(
    inventory_df: pd.DataFrame,
    classes: List[str],
    output_path: Path,
    base_dir: Path,
) -> None:
    """Render 3x3 grid showing one representative sample per class."""
    valid_df = inventory_df[inventory_df["is_valid"]].copy()
    fig, axes = plt.subplots(3, 3, figsize=(10, 10), dpi=300)
    axes = axes.flatten()

    for idx, cls_name in enumerate(classes[:9]):
        ax = axes[idx]
        subset = valid_df[valid_df["class_label"] == cls_name]
        if not subset.empty:
            rel_path = subset.iloc[0]["relative_path"]
            full_path = PROJECT_ROOT / rel_path if not Path(rel_path).is_absolute() else Path(rel_path)
            if not full_path.exists():
                full_path = base_dir / rel_path

            if full_path.is_file():
                try:
                    with Image.open(full_path) as img:
                        w, h = img.size
                        ax.imshow(img.convert("RGB"))
                        ax.set_title(f"{cls_name}\n({w}x{h} px)", fontsize=10, fontweight="bold")
                except Exception:
                    ax.text(0.5, 0.5, f"{cls_name}\n(unreadable)", ha="center", va="center")
            else:
                ax.text(0.5, 0.5, f"{cls_name}\n(file missing)", ha="center", va="center")
        else:
            ax.text(0.5, 0.5, f"{cls_name}\n(0 samples)", ha="center", va="center")

        ax.axis("off")

    plt.suptitle("RealWaste Representative Class Grid (9 Material Categories)", fontsize=13, fontweight="bold", y=0.98)
    plt.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    logger.info("Saved representative class grid to: %s", output_path)


def plot_channel_distributions(
    inventory_df: pd.DataFrame,
    output_path: Path,
    sample_size: int = 150,
) -> None:
    """Compute and plot mean RGB intensity distributions across sampled images."""
    valid_df = inventory_df[inventory_df["is_valid"]].copy()
    if len(valid_df) > sample_size:
        sample_df = valid_df.sample(n=sample_size, random_state=42)
    else:
        sample_df = valid_df

    r_means: List[float] = []
    g_means: List[float] = []
    b_means: List[float] = []

    for _, row in sample_df.iterrows():
        p = PROJECT_ROOT / row["relative_path"] if not Path(row["relative_path"]).is_absolute() else Path(row["relative_path"])
        if p.is_file():
            try:
                with Image.open(p) as img:
                    arr = np.array(img.convert("RGB"), dtype=np.float32)
                    r_means.append(float(arr[:, :, 0].mean()))
                    g_means.append(float(arr[:, :, 1].mean()))
                    b_means.append(float(arr[:, :, 2].mean()))
            except Exception:
                pass

    if not r_means:
        logger.warning("No images available to plot RGB channel distributions.")
        return

    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=300)
    bins = np.linspace(0, 255, 30)
    ax.hist(r_means, bins=bins, color="red", alpha=0.5, label=f"Red Channel (μ={np.mean(r_means):.1f})")
    ax.hist(g_means, bins=bins, color="green", alpha=0.5, label=f"Green Channel (μ={np.mean(g_means):.1f})")
    ax.hist(b_means, bins=bins, color="blue", alpha=0.5, label=f"Blue Channel (μ={np.mean(b_means):.1f})")

    ax.set_title("RGB Channel Mean Intensity Distribution (Sample N=" + str(len(r_means)) + ")", fontsize=12, fontweight="bold")
    ax.set_xlabel("Mean Channel Intensity [0-255]", fontsize=10)
    ax.set_ylabel("Image Count", fontsize=10)
    ax.legend(frameon=True)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    logger.info("Saved channel distribution plot to: %s", output_path)


def compute_imbalance_metrics(inventory_df: pd.DataFrame) -> Dict[str, Any]:
    """Calculate imbalance ratio and Gini coefficient over class counts."""
    valid_df = inventory_df[inventory_df["is_valid"]]
    counts = valid_df["class_label"].value_counts().values
    if len(counts) == 0:
        return {}

    max_c = float(np.max(counts))
    min_c = float(np.min(counts))
    imbalance_ratio = round(max_c / max(min_c, 1), 2)

    # Gini coefficient
    sorted_counts = np.sort(counts)
    n = len(sorted_counts)
    index = np.arange(1, n + 1)
    gini = float((np.sum((2 * index - n - 1) * sorted_counts)) / (n * np.sum(sorted_counts)))

    return {
        "max_class_count": int(max_c),
        "min_class_count": int(min_c),
        "imbalance_ratio": imbalance_ratio,
        "gini_coefficient": round(gini, 3),
        "total_valid_samples": int(len(valid_df)),
    }


def run_eda(
    inventory_path: Optional[Path] = None,
    figures_dir: Optional[Path] = None,
    metrics_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Execute complete EDA pipeline and generate all figures."""
    inv_path = inventory_path or (DATA_MANIFESTS_DIR / "dataset_inventory.csv")
    fig_dir = figures_dir or RESULTS_FIGURES_DIR
    met_dir = metrics_dir or RESULTS_METRICS_DIR

    if not inv_path.is_file():
        raise FileNotFoundError(f"Inventory CSV not found at {inv_path}. Run inventory first.")

    df = pd.read_csv(inv_path)
    config = load_config()
    classes = config.get("dataset", {}).get("classes", [])

    # 1. Class Distribution
    plot_class_distribution(df, fig_dir / "class_distribution.png")

    # 2. Dimension Distribution
    plot_dimension_distribution(df, fig_dir / "dimension_distribution.png")

    # 3. Representative Grid
    plot_representative_grid(df, classes, fig_dir / "representative_grid.png", base_dir=DATA_RAW_DIR)

    # 4. RGB Channels
    plot_channel_distributions(df, fig_dir / "channel_distribution.png")

    # 5. Imbalance & Summary Metrics
    metrics = compute_imbalance_metrics(df)
    summary_path = met_dir / "eda_summary.json"
    met_dir.mkdir(parents=True, exist_ok=True)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    logger.info("EDA figures generated in: %s", fig_dir)
    logger.info("EDA summary metrics saved to: %s", summary_path)
    return metrics


def main() -> None:
    """CLI entrypoint for EDA."""
    setup_logging()
    parser = argparse.ArgumentParser(description="Run EDA on dataset inventory.")
    parser.add_argument("--inventory", type=Path, default=None, help="Path to inventory CSV.")
    parser.add_argument("--fig-dir", type=Path, default=RESULTS_FIGURES_DIR, help="Figures output folder.")
    parser.add_argument("--met-dir", type=Path, default=RESULTS_METRICS_DIR, help="Metrics output folder.")
    args = parser.parse_args()

    run_eda(inventory_path=args.inventory, figures_dir=args.fig_dir, metrics_dir=args.met_dir)


if __name__ == "__main__":
    main()
