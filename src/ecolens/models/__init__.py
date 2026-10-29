"""Model architectures: Baseline Custom CNN and Transfer Learning (MobileNetV2)."""

from ecolens.models.custom_cnn import build_custom_cnn, build_custom_cnn_from_config

__all__ = ["build_custom_cnn", "build_custom_cnn_from_config"]
