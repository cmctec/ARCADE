"""
Stage 2: Stenosis Detection & Severity Grading

Architecture: Two-headed CNN with EfficientNet-B4 backbone
Head 1: Binary classification per vessel segment (stenotic vs healthy)
Head 2: Severity grading (mild, moderate, severe)
Output: Stenosis predictions with severity scores
"""

from .model import StenosisDetector
from .heads import BinaryClassificationHead, SeverityGradingHead
from .train import StenosisTrainer
from .inference import StenosisInference

__all__ = [
    "StenosisDetector",
    "BinaryClassificationHead",
    "SeverityGradingHead",
    "StenosisTrainer",
    "StenosisInference"
]
