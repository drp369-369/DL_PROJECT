"""Lightweight Spatial Kernel-SHAP Demonstration for EcoLens AI 2.0 (Stage E).

Approximates Shapley values over a coarse S x S spatial superpixel grid using
the exact Kernel-SHAP weighting kernel and ridge-regularized weighted least
squares. Works with any Keras or TFLite predictor in < 1 second on CPU.

Note: Visual attributions (Grad-CAM and SHAP) are approximate local
explanations and do not prove semantic correctness of a prediction.
"""

import math
from typing import Callable, Dict, Optional, Tuple

import numpy as np


def compute_spatial_shap(
    image_rgb: np.ndarray,
    predict_probs_fn: Callable[[np.ndarray], np.ndarray],
    target_class_idx: Optional[int] = None,
    grid_size: int = 4,
    num_samples: int = 64,
    seed: int = 42,
) -> Dict[str, object]:
    """Estimate spatial patch Shapley attributions for a single RGB image.

    Args:
        image_rgb: Input RGB image array of shape (H, W, 3) in [0, 255] uint8 or float.
        predict_probs_fn: Callable mapping batch (N, H, W, 3) uint8/float RGB -> (N, C) probs.
        target_class_idx: Class index to explain; defaults to argmax on original image.
        grid_size: Spatial grid resolution (e.g. 4 -> 4x4 = 16 patches).
        num_samples: Number of coalition masks to evaluate (keeps CPU runtime < 1s).
        seed: Random seed for mask sampling.

    Returns:
        Dictionary with `shap_grid` (grid_size, grid_size), `shap_map` (H, W),
        `target_class_idx`, `base_value`, and `predicted_value`.
    """
    h, w, _ = image_rgb.shape
    orig_probs = predict_probs_fn(np.expand_dims(image_rgb, axis=0))[0]
    if target_class_idx is None:
        target_class_idx = int(np.argmax(orig_probs))

    # Baseline reference image: channel-wise mean color of input
    baseline = np.ones_like(image_rgb, dtype=np.float32) * np.mean(image_rgb, axis=(0, 1), keepdims=True)
    base_probs = predict_probs_fn(np.expand_dims(baseline.astype(image_rgb.dtype), axis=0))[0]
    base_val = float(base_probs[target_class_idx])
    pred_val = float(orig_probs[target_class_idx])

    m_patches = grid_size * grid_size
    rng = np.random.default_rng(seed)

    # Sample binary coalition masks excluding all-0 and all-1
    masks = np.zeros((num_samples, m_patches), dtype=np.float32)
    weights = np.zeros(num_samples, dtype=np.float32)

    y_edges = np.linspace(0, h, grid_size + 1, dtype=int)
    x_edges = np.linspace(0, w, grid_size + 1, dtype=int)

    masked_images = np.repeat(np.expand_dims(baseline, axis=0), num_samples, axis=0)

    for s in range(num_samples):
        k = int(rng.integers(1, m_patches))
        active = rng.choice(m_patches, size=k, replace=False)
        masks[s, active] = 1.0
        # Shapley kernel weight: (M - 1) / (C(M, k) * k * (M - k))
        comb = math.comb(m_patches, k)
        weights[s] = (m_patches - 1.0) / max(comb * k * (m_patches - k), 1e-12)

        for idx in active:
            r, c = divmod(int(idx), grid_size)
            masked_images[s, y_edges[r] : y_edges[r + 1], x_edges[c] : x_edges[c + 1]] = image_rgb[
                y_edges[r] : y_edges[r + 1], x_edges[c] : x_edges[c + 1]
            ]

    probs = predict_probs_fn(masked_images.astype(image_rgb.dtype))[:, target_class_idx]
    y_centered = probs - base_val

    # Weighted ridge regression: (Z^T W Z + reg I)^-1 Z^T W y
    w_diag = weights[:, None]
    zt_w = masks.T * weights[None, :]
    gram = zt_w @ masks + 1e-3 * np.eye(m_patches)
    phi = np.linalg.solve(gram, zt_w @ y_centered)

    shap_grid = phi.reshape((grid_size, grid_size))
    shap_map = np.zeros((h, w), dtype=np.float32)
    for r in range(grid_size):
        for c in range(grid_size):
            shap_map[y_edges[r] : y_edges[r + 1], x_edges[c] : x_edges[c + 1]] = shap_grid[r, c]

    return {
        "shap_grid": shap_grid,
        "shap_map": shap_map,
        "target_class_idx": target_class_idx,
        "base_value": base_val,
        "predicted_value": pred_val,
        "grid_size": grid_size,
        "num_samples": num_samples,
    }
