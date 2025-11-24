"""
Stage 1: Vessel Segmentation & Classification

Architecture: Modified Mask R-CNN or YOLACT++
Task: Instance segmentation of 25 vessel classes (per SYNTAX)
Output: Pixel-level masks + class labels for each vessel segment
"""

from .model import MaskRCNN, YOLACT
from .backbone import ResNetFPN
from .train import VesselSegmentationTrainer
from .inference import VesselSegmentationInference

__all__ = [
    "MaskRCNN",
    "YOLACT",
    "ResNetFPN",
    "VesselSegmentationTrainer",
    "VesselSegmentationInference"
]
