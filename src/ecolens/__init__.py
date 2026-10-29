"""EcoLens AI: Explainable Smart Waste Classification and Intelligent Recycling Assistant.

A modular Deep Learning system combining custom CNNs, transfer learning (MobileNetV2),
Grad-CAM explainability, and edge optimization (TFLite) for automated waste classification.
"""

from ecolens.utils import paths, logger, config

__version__ = "0.1.0"
__author__ = "EcoLens AI Team"

__all__ = ["paths", "logger", "config", "__version__"]
