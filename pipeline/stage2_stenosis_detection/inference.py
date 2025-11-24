"""
Inference Script for Stage 2: Stenosis Detection

Provides functions for:
- Loading trained models
- Running inference on vessel segment patches
- Integrating with Stage 1 outputs
"""

import torch
import numpy as np
import cv2
from pathlib import Path
from typing import Dict, List, Optional, Union
from tqdm import tqdm

from .model import StenosisDetector
from .utils import PatchExtractor
import sys
sys.path.append(str(Path(__file__).parent.parent))
from config import PipelineConfig, STENOSIS_GRADES


class StenosisInference:
    """
    Inference engine for stenosis detection.

    Takes Stage 1 outputs (vessel segments) and predicts:
    - Whether each segment contains stenosis
    - Severity grade of stenosis
    """

    def __init__(
        self,
        checkpoint_path: str,
        config: Optional[PipelineConfig] = None,
        device: Optional[str] = None,
    ):
        self.config = config or PipelineConfig()
        self.device = torch.device(
            device or (self.config.device if torch.cuda.is_available() else "cpu")
        )

        # Load model
        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        self.model = StenosisDetector(
            backbone=self.config.stage2.backbone,
            pretrained=False,
            in_channels=self.config.data.num_channels,
            num_severity_classes=self.config.stage2.num_severity_classes,
        )
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(self.device)
        self.model.eval()

        # Patch extractor
        self.patch_extractor = PatchExtractor(
            output_size=self.config.stage2.input_size,
        )

        # CLAHE for preprocessing
        if self.config.data.use_clahe:
            self.clahe = cv2.createCLAHE(
                clipLimit=self.config.data.clahe_clip_limit,
                tileGridSize=self.config.data.clahe_tile_size,
            )
        else:
            self.clahe = None

    def preprocess_patch(self, patch: np.ndarray) -> torch.Tensor:
        """Preprocess a single patch"""
        if self.clahe is not None:
            patch = self.clahe.apply(patch.astype(np.uint8))

        # Resize
        patch = cv2.resize(patch, self.config.stage2.input_size)

        # Normalize
        patch = patch.astype(np.float32) / 255.0

        # Convert to tensor
        tensor = torch.from_numpy(patch).unsqueeze(0).unsqueeze(0)
        return tensor

    @torch.no_grad()
    def predict_patch(
        self,
        patch: Union[np.ndarray, torch.Tensor],
        threshold: float = 0.5,
    ) -> Dict[str, Union[int, float, np.ndarray]]:
        """
        Predict stenosis for a single patch.

        Args:
            patch: Vessel segment patch
            threshold: Binary classification threshold

        Returns:
            Prediction dictionary
        """
        if isinstance(patch, np.ndarray):
            tensor = self.preprocess_patch(patch)
        else:
            tensor = patch

        tensor = tensor.to(self.device)

        predictions = self.model.predict(tensor, threshold)

        return {
            'is_stenotic': predictions['is_stenotic'].item(),
            'stenotic_prob': predictions['stenotic_prob'].item(),
            'severity_class': predictions['severity_class'].item(),
            'severity_name': STENOSIS_GRADES.get(predictions['severity_class'].item(), 'unknown'),
            'severity_probs': predictions['severity_probs'].cpu().numpy().flatten(),
        }

    @torch.no_grad()
    def predict_batch(
        self,
        patches: List[np.ndarray],
        threshold: float = 0.5,
    ) -> List[Dict]:
        """Predict stenosis for a batch of patches"""
        results = []
        for patch in patches:
            result = self.predict_patch(patch, threshold)
            results.append(result)
        return results

    def process_stage1_output(
        self,
        image: np.ndarray,
        stage1_predictions: Dict[str, np.ndarray],
        threshold: float = 0.5,
    ) -> Dict[str, List]:
        """
        Process Stage 1 outputs and predict stenosis for each vessel segment.

        Args:
            image: Original image
            stage1_predictions: Output from Stage 1 (masks, boxes, labels)
            threshold: Binary classification threshold

        Returns:
            Dictionary with stenosis predictions for each segment
        """
        # Extract patches
        patches = self.patch_extractor.extract_from_predictions(image, stage1_predictions)

        # Predict stenosis for each patch
        results = {
            'vessel_classes': [],
            'is_stenotic': [],
            'stenotic_probs': [],
            'severity_classes': [],
            'severity_names': [],
            'bboxes': [],
        }

        for patch_info in patches:
            pred = self.predict_patch(patch_info['patch'], threshold)

            results['vessel_classes'].append(patch_info['vessel_class'])
            results['is_stenotic'].append(pred['is_stenotic'])
            results['stenotic_probs'].append(pred['stenotic_prob'])
            results['severity_classes'].append(pred['severity_class'])
            results['severity_names'].append(pred['severity_name'])
            results['bboxes'].append(patch_info['bbox'])

        return results

    def visualize(
        self,
        image: np.ndarray,
        stage1_predictions: Dict[str, np.ndarray],
        stenosis_predictions: Dict[str, List],
        alpha: float = 0.5,
    ) -> np.ndarray:
        """
        Visualize stenosis predictions on the original image.

        Args:
            image: Original image
            stage1_predictions: Stage 1 outputs
            stenosis_predictions: Stage 2 outputs
            alpha: Overlay transparency

        Returns:
            Visualization image
        """
        # Convert to color
        if len(image.shape) == 2:
            vis = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        else:
            vis = image.copy()

        # Color coding for severity
        severity_colors = {
            0: (0, 255, 0),    # Healthy - Green
            1: (0, 255, 255),  # Mild - Yellow
            2: (0, 165, 255),  # Moderate - Orange
            3: (0, 0, 255),    # Severe - Red
            4: (128, 0, 128),  # Occluded - Purple
        }

        masks = stage1_predictions['masks']
        labels = stage1_predictions['labels']

        for i, (mask, vessel_label) in enumerate(zip(masks, labels)):
            if i >= len(stenosis_predictions['is_stenotic']):
                continue

            is_stenotic = stenosis_predictions['is_stenotic'][i]
            severity = stenosis_predictions['severity_classes'][i]

            if is_stenotic:
                color = severity_colors.get(severity, (255, 255, 255))

                # Draw mask overlay
                mask_overlay = np.zeros_like(vis)
                mask_overlay[mask > 0.5] = color
                vis = cv2.addWeighted(vis, 1, mask_overlay, alpha, 0)

                # Draw bounding box
                bbox = stenosis_predictions['bboxes'][i]
                x1, y1, x2, y2 = [int(v) for v in bbox]
                cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)

                # Add label
                severity_name = stenosis_predictions['severity_names'][i]
                prob = stenosis_predictions['stenotic_probs'][i]
                label = f"{severity_name}: {prob:.2f}"
                cv2.putText(vis, label, (x1, y1 - 5),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        return vis


def run_inference(
    stage2_checkpoint: str,
    image_path: str,
    stage1_predictions: Dict[str, np.ndarray],
    config: Optional[PipelineConfig] = None,
) -> Dict[str, List]:
    """
    Convenience function for running Stage 2 inference.

    Args:
        stage2_checkpoint: Path to Stage 2 model checkpoint
        image_path: Path to input image
        stage1_predictions: Output from Stage 1
        config: Pipeline configuration

    Returns:
        Stenosis predictions dictionary
    """
    inference = StenosisInference(stage2_checkpoint, config)

    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(f"Image not found: {image_path}")

    return inference.process_stage1_output(image, stage1_predictions)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Stage 2 Inference")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--image", type=str, required=True)
    parser.add_argument("--stage1-results", type=str, required=True)
    parser.add_argument("--output", type=str)
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()

    # Load Stage 1 results
    import json
    with open(args.stage1_results, 'r') as f:
        stage1_predictions = json.load(f)

    # Run inference
    results = run_inference(
        args.checkpoint,
        args.image,
        stage1_predictions,
    )

    print("Stenosis Detection Results:")
    for i, (vessel, stenotic, severity) in enumerate(zip(
        results['vessel_classes'],
        results['is_stenotic'],
        results['severity_names'],
    )):
        status = f"STENOTIC ({severity})" if stenotic else "HEALTHY"
        print(f"  Vessel {i} (class {vessel}): {status}")
