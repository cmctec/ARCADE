"""
ARCADE Multi-Task Coronary Artery Analysis Pipeline

A comprehensive pipeline for:
- Stage 1: Vessel Segmentation & Classification (Mask R-CNN / YOLACT++)
- Stage 2: Stenosis Detection & Severity Grading (EfficientNet-B4)
- Stage 3: SYNTAX Scoring (Rule-based + Learned weights)
- Output: Clinical Risk Report with visualization
"""

from .config import PipelineConfig

__version__ = "1.0.0"
__all__ = ["PipelineConfig"]
