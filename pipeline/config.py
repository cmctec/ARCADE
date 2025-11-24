"""
Global Configuration for ARCADE Multi-Task Pipeline

Contains all hyperparameters, paths, and settings for:
- Data loading and preprocessing
- Model architectures (Stage 1, 2, 3)
- Training parameters
- Inference settings
- Visualization options
"""

import os
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional
from pathlib import Path


# SYNTAX Vessel Classes (25 classes per SYNTAX scoring system)
VESSEL_CLASSES = {
    0: "background",
    1: "RCA_proximal",
    2: "RCA_mid",
    3: "RCA_distal",
    4: "PDA",
    5: "LM",  # Left Main
    6: "LAD_proximal",
    7: "LAD_mid",
    8: "LAD_distal",
    9: "D1",  # First diagonal
    10: "D2",  # Second diagonal
    11: "LCx_proximal",
    12: "LCx_distal",
    13: "OM1",  # First obtuse marginal
    14: "OM2",  # Second obtuse marginal
    15: "PLB",  # Posterolateral branch
    16: "Ramus",
    17: "9a",   # Additional segments per SYNTAX
    18: "10a",
    19: "12a",
    20: "12b",
    21: "14a",
    22: "14b",
    23: "16a",
    24: "16b",
    25: "16c",
}

# Stenosis severity grades
STENOSIS_GRADES = {
    0: "healthy",
    1: "mild",      # 1-49% stenosis
    2: "moderate",  # 50-69% stenosis
    3: "severe",    # 70-99% stenosis
    4: "occluded",  # 100% stenosis (total occlusion)
}

# SYNTAX segment weights (based on myocardial territory at risk)
SYNTAX_SEGMENT_WEIGHTS = {
    "LM": 5.0,
    "LAD_proximal": 3.5,
    "LAD_mid": 2.5,
    "LAD_distal": 1.0,
    "D1": 1.0,
    "D2": 0.5,
    "LCx_proximal": 2.5,
    "LCx_distal": 1.5,
    "OM1": 1.0,
    "OM2": 0.5,
    "RCA_proximal": 1.0,
    "RCA_mid": 1.0,
    "RCA_distal": 1.0,
    "PDA": 1.0,
    "PLB": 0.5,
    "Ramus": 1.0,
}


@dataclass
class DataConfig:
    """Data-related configuration"""
    # Paths
    data_root: Path = Path("/home/user/ARCADE/data")
    train_images_dir: Path = Path("/home/user/ARCADE/data/train/images")
    train_annotations: Path = Path("/home/user/ARCADE/data/train/annotations.json")
    val_images_dir: Path = Path("/home/user/ARCADE/data/val/images")
    val_annotations: Path = Path("/home/user/ARCADE/data/val/annotations.json")
    test_images_dir: Path = Path("/home/user/ARCADE/data/test/images")

    # Image settings
    image_size: Tuple[int, int] = (512, 512)
    num_channels: int = 1  # Grayscale X-ray

    # Data splits
    train_ratio: float = 0.7
    val_ratio: float = 0.15
    test_ratio: float = 0.15

    # Preprocessing
    use_clahe: bool = True
    clahe_clip_limit: float = 2.0
    clahe_tile_size: Tuple[int, int] = (8, 8)
    normalize: bool = True

    # Augmentation
    use_augmentation: bool = True
    horizontal_flip_prob: float = 0.5
    vertical_flip_prob: float = 0.5
    rotation_range: int = 15
    scale_range: Tuple[float, float] = (0.9, 1.1)


@dataclass
class Stage1Config:
    """Stage 1: Vessel Segmentation & Classification"""
    # Architecture choice
    architecture: str = "mask_rcnn"  # "mask_rcnn" or "yolact"

    # Backbone
    backbone: str = "resnet50"  # "resnet50", "resnet101"
    pretrained: bool = True
    fpn_channels: int = 256

    # Mask R-CNN specific
    roi_pool_size: int = 14
    mask_pool_size: int = 28
    num_classes: int = 26  # 25 vessels + background

    # RPN settings
    rpn_anchor_scales: Tuple[int, ...] = (32, 64, 128, 256, 512)
    rpn_anchor_ratios: Tuple[float, ...] = (0.5, 1.0, 2.0)
    rpn_nms_threshold: float = 0.7
    rpn_pre_nms_top_n: int = 2000
    rpn_post_nms_top_n: int = 1000

    # Detection settings
    detection_min_confidence: float = 0.5
    detection_nms_threshold: float = 0.3
    max_detections: int = 100

    # Training
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    batch_size: int = 2
    num_epochs: int = 100

    # Loss weights
    rpn_cls_weight: float = 1.0
    rpn_bbox_weight: float = 1.0
    rcnn_cls_weight: float = 1.0
    rcnn_bbox_weight: float = 1.0
    mask_weight: float = 1.0


@dataclass
class Stage2Config:
    """Stage 2: Stenosis Detection & Severity Grading"""
    # Backbone
    backbone: str = "efficientnet_b4"
    pretrained: bool = True

    # Input
    input_size: Tuple[int, int] = (224, 224)  # Cropped vessel segment

    # Classification head
    num_stenosis_classes: int = 2  # stenotic vs healthy
    num_severity_classes: int = 5  # healthy, mild, moderate, severe, occluded

    # Architecture
    feature_dim: int = 1792  # EfficientNet-B4 output
    hidden_dim: int = 512
    dropout_rate: float = 0.3

    # Training
    learning_rate: float = 1e-4
    weight_decay: float = 1e-5
    batch_size: int = 32
    num_epochs: int = 50

    # Loss weights (multi-task)
    binary_cls_weight: float = 1.0
    severity_cls_weight: float = 0.5

    # Class weights for imbalanced data
    use_class_weights: bool = True
    stenosis_class_weights: List[float] = field(default_factory=lambda: [1.0, 3.0])
    severity_class_weights: List[float] = field(default_factory=lambda: [1.0, 2.0, 3.0, 4.0, 5.0])


@dataclass
class Stage3Config:
    """Stage 3: SYNTAX Scoring"""
    # Scoring method
    use_learned_weights: bool = True

    # Rule-based parameters
    base_segment_weights: Dict[str, float] = field(default_factory=lambda: SYNTAX_SEGMENT_WEIGHTS)

    # Severity multipliers
    severity_multipliers: Dict[str, float] = field(default_factory=lambda: {
        "healthy": 0.0,
        "mild": 0.5,
        "moderate": 1.0,
        "severe": 2.0,
        "occluded": 2.5,
    })

    # Lesion modifiers
    bifurcation_multiplier: float = 1.5
    trifurcation_multiplier: float = 2.0
    ostial_multiplier: float = 1.5
    total_occlusion_bonus: float = 5.0

    # Learned weight network
    hidden_dims: List[int] = field(default_factory=lambda: [128, 64, 32])
    dropout_rate: float = 0.2
    learning_rate: float = 1e-3

    # Risk stratification thresholds
    low_risk_threshold: float = 22.0
    intermediate_risk_threshold: float = 32.0
    # Above 32 = high risk


@dataclass
class VisualizationConfig:
    """Visualization settings"""
    # Output paths
    output_dir: Path = Path("/home/user/ARCADE/pipeline/outputs/visualizations")

    # Figure settings
    figure_dpi: int = 150
    figure_format: str = "png"  # "png", "pdf", "svg"

    # Color schemes
    vessel_colormap: str = "tab20"
    stenosis_colormap: str = "RdYlGn_r"

    # Plot settings
    show_confidence_intervals: bool = True
    confidence_level: float = 0.95

    # Dashboard
    enable_interactive: bool = True


@dataclass
class PipelineConfig:
    """Master configuration for the entire pipeline"""
    # Sub-configs
    data: DataConfig = field(default_factory=DataConfig)
    stage1: Stage1Config = field(default_factory=Stage1Config)
    stage2: Stage2Config = field(default_factory=Stage2Config)
    stage3: Stage3Config = field(default_factory=Stage3Config)
    visualization: VisualizationConfig = field(default_factory=VisualizationConfig)

    # Global settings
    device: str = "cuda"  # "cuda" or "cpu"
    num_workers: int = 4
    seed: int = 42

    # Checkpoints
    checkpoint_dir: Path = Path("/home/user/ARCADE/pipeline/checkpoints")
    save_best_only: bool = True

    # Logging
    log_dir: Path = Path("/home/user/ARCADE/pipeline/logs")
    log_level: str = "INFO"
    use_tensorboard: bool = True
    use_wandb: bool = False
    wandb_project: str = "arcade-coronary-analysis"

    # Inference
    inference_batch_size: int = 1
    inference_time_limit: float = 5.0  # seconds per image (challenge constraint)

    def __post_init__(self):
        """Create directories if they don't exist"""
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.visualization.output_dir.mkdir(parents=True, exist_ok=True)

    @classmethod
    def from_yaml(cls, yaml_path: str) -> "PipelineConfig":
        """Load configuration from YAML file"""
        import yaml
        with open(yaml_path, 'r') as f:
            config_dict = yaml.safe_load(f)
        return cls(**config_dict)

    def to_yaml(self, yaml_path: str) -> None:
        """Save configuration to YAML file"""
        import yaml
        from dataclasses import asdict
        with open(yaml_path, 'w') as f:
            yaml.dump(asdict(self), f, default_flow_style=False)


# Default configuration instance
default_config = PipelineConfig()
