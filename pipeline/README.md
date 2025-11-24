# ARCADE Multi-Task Coronary Artery Analysis Pipeline

Comprehensive deep learning pipeline for automated coronary artery disease assessment from X-ray angiography images.

## Overview

This pipeline implements a three-stage approach for complete coronary artery analysis:

1. **Stage 1**: Vessel Segmentation & Classification (Mask R-CNN / YOLACT++)
2. **Stage 2**: Stenosis Detection & Severity Grading (EfficientNet-B4 Two-Headed CNN)
3. **Stage 3**: SYNTAX Scoring (Rule-based + Learned Weights)
4. **Output**: Clinical Risk Report with comprehensive visualization

## Architecture

```
Input: XCA Image (512x512)
         ↓
┌─────────────────────────────────────┐
│  STAGE 1: Vessel Segmentation       │
│  Architecture: Mask R-CNN/YOLACT++  │
│  Output: 25-class instance masks    │
└───────────────┬─────────────────────┘
                ↓
┌─────────────────────────────────────┐
│  STAGE 2: Stenosis Detection        │
│  Architecture: EfficientNet-B4      │
│  - Head 1: Binary (stenotic/healthy)│
│  - Head 2: Severity grading         │
└───────────────┬─────────────────────┘
                ↓
┌─────────────────────────────────────┐
│  STAGE 3: SYNTAX Scoring            │
│  - Rule-based algorithm             │
│  - Learned weight refinement        │
│  - Risk stratification              │
└───────────────┬─────────────────────┘
                ↓
      Clinical Risk Report
```

## Installation

```bash
# Clone repository
cd ARCADE/pipeline

# Install dependencies
pip install torch torchvision
pip install opencv-python albumentations
pip install scikit-learn scikit-image
pip install matplotlib seaborn
pip install SimpleITK pycocotools
pip install pyyaml
```

## Quick Start

### Single Image Processing

```bash
python run_pipeline.py \
    --image /path/to/image.png \
    --patient-id PATIENT_001 \
    --stage1-checkpoint checkpoints/stage1/best.pth \
    --stage2-checkpoint checkpoints/stage2/best.pth \
    --output-dir outputs/ \
    --report-format pdf
```

### Batch Processing

```bash
python run_pipeline.py \
    --image-dir /path/to/images/ \
    --stage1-checkpoint checkpoints/stage1/best.pth \
    --stage2-checkpoint checkpoints/stage2/best.pth \
    --output-dir batch_results/ \
    --report-format pdf
```

## Training

### Stage 1: Vessel Segmentation

```bash
python -m stage1_vessel_segmentation.train \
    --model mask_rcnn \
    --epochs 100 \
    --batch-size 2 \
    --lr 1e-4
```

### Stage 2: Stenosis Detection

```bash
python -m stage2_stenosis_detection.train \
    --epochs 50 \
    --batch-size 32 \
    --lr 1e-4
```

## Configuration

Edit `config.py` to customize:
- Model architectures
- Hyperparameters
- Data paths
- Visualization settings

Or use YAML config:

```bash
python run_pipeline.py --config custom_config.yaml --image image.png
```

## Pipeline Components

### Stage 1: Vessel Segmentation
- **Models**: Mask R-CNN (two-stage), YOLACT (single-stage)
- **Backbone**: ResNet-50/101 with FPN
- **Output**: Instance masks for 25 vessel classes (SYNTAX segments)
- **Metrics**: mAP, F1 score per class

### Stage 2: Stenosis Detection
- **Model**: EfficientNet-B4 with dual classification heads
- **Tasks**:
  - Binary classification (stenotic vs healthy)
  - Severity grading (5 classes: healthy, mild, moderate, severe, occluded)
- **Features**: Attention mechanism, multi-task learning
- **Metrics**: F1, ROC-AUC, confusion matrix

### Stage 3: SYNTAX Scoring
- **Components**:
  - Rule-based SYNTAX algorithm (clinical guidelines)
  - Learned weight network for refinement
  - SYNTAX II score (with clinical factors)
- **Risk Stratification**:
  - Low risk: ≤22
  - Intermediate: 23-32
  - High risk: ≥33

## Outputs

1. **Clinical Reports** (PDF/HTML/JSON)
   - Patient risk stratification
   - Lesion-by-lesion analysis
   - Treatment recommendations
   - Visualizations

2. **Visualizations**
   - Vessel segmentation overlay
   - Stenosis severity maps
   - SYNTAX score breakdown
   - Dataset-wide performance metrics

3. **Data Exports**
   - COCO format annotations
   - JSON results
   - Performance metrics

## Directory Structure

```
pipeline/
├── config.py                          # Global configuration
├── run_pipeline.py                    # Main orchestrator
├── stage1_vessel_segmentation/
│   ├── model.py                       # Mask R-CNN / YOLACT
│   ├── backbone.py                    # ResNet-FPN
│   ├── train.py                       # Training script
│   ├── inference.py                   # Inference engine
│   └── utils.py                       # Data loaders, metrics
├── stage2_stenosis_detection/
│   ├── model.py                       # EfficientNet-B4
│   ├── heads.py                       # Classification heads
│   ├── train.py                       # Training script
│   ├── inference.py                   # Inference engine
│   └── utils.py                       # Patch extraction, metrics
├── stage3_syntax_scoring/
│   ├── scorer.py                      # Main SYNTAX scorer
│   ├── rules.py                       # Rule-based algorithm
│   ├── learned_weights.py             # Neural weight network
│   └── utils.py                       # Visualization
├── report/
│   └── generator.py                   # Clinical report generator
├── visualization/
│   ├── plots.py                       # Dataset-wide plotting
│   └── metrics_dashboard.py           # Performance dashboard
└── checkpoints/                       # Model weights
```

## Performance

- **Inference Time**: <5 seconds per image (GPU)
- **Stage 1 mAP**: Target >0.70
- **Stage 2 F1**: Target >0.85 (binary), >0.75 (severity)
- **SYNTAX Score**: Correlation with expert scoring >0.90

## Evaluation

The pipeline includes comprehensive evaluation tools:

```python
from visualization.plots import ResultsPlotter

plotter = ResultsPlotter(output_dir="evaluation")

# Plot segmentation performance
plotter.plot_segmentation_performance(stage1_results)

# Plot stenosis detection metrics
plotter.plot_stenosis_detection_metrics(y_true, y_pred, y_scores)

# Plot SYNTAX score distribution
plotter.plot_syntax_score_distribution(syntax_scores)
```

## Citation

If you use this pipeline, please cite the ARCADE challenge:

```bibtex
@inproceedings{arcade2023,
  title={ARCADE: Automated Region-based Coronary Artery Disease Diagnostics Using X-ray Angiography Images},
  booktitle={MICCAI 2023},
  year={2023}
}
```

## License

MIT License

## Contact

For questions and support, please open an issue in the GitHub repository.

## Acknowledgments

- ARCADE Challenge organizers
- MICCAI 2023
- SYNTAX Score Consortium
