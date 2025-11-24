"""
Inference Script for Stage 1: Vessel Segmentation

Provides functions for:
- Loading trained models
- Running inference on single images or batches
- Post-processing predictions
- Exporting results to COCO format
"""

import torch
import torch.nn.functional as F
import numpy as np
import cv2
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union
import json
from tqdm import tqdm

from .model import MaskRCNN, YOLACT
from .utils import masks_to_coco_format
import sys
sys.path.append(str(Path(__file__).parent.parent))
from config import PipelineConfig


class VesselSegmentationInference:
    """
    Inference engine for vessel segmentation models.

    Handles:
    - Model loading
    - Image preprocessing
    - Prediction generation
    - Post-processing (NMS, thresholding)
    - Result formatting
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

        # Load checkpoint and determine model type
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        model_config = checkpoint.get('config', {})
        self.model_type = model_config.get('model_type', 'mask_rcnn')

        # Build model
        self.model = self._build_model(model_config)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(self.device)
        self.model.eval()

        # Setup CLAHE for preprocessing
        if self.config.data.use_clahe:
            self.clahe = cv2.createCLAHE(
                clipLimit=self.config.data.clahe_clip_limit,
                tileGridSize=self.config.data.clahe_tile_size,
            )
        else:
            self.clahe = None

    def _build_model(self, model_config: Dict) -> torch.nn.Module:
        """Build model based on checkpoint config"""
        num_classes = model_config.get('num_classes', self.config.stage1.num_classes)
        backbone = model_config.get('backbone', self.config.stage1.backbone)

        if self.model_type == "mask_rcnn":
            return MaskRCNN(
                num_classes=num_classes,
                backbone_name=backbone,
                pretrained=False,
                in_channels=self.config.data.num_channels,
            )
        else:
            return YOLACT(
                num_classes=num_classes,
                backbone_name=backbone,
                pretrained=False,
                in_channels=self.config.data.num_channels,
            )

    def preprocess(self, image: np.ndarray) -> torch.Tensor:
        """
        Preprocess image for inference.

        Args:
            image: Input image (H, W) or (H, W, C)

        Returns:
            Preprocessed tensor (1, 1, H, W)
        """
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # Store original size for mask resizing
        self.original_size = image.shape[:2]

        # Apply CLAHE
        if self.clahe is not None:
            image = self.clahe.apply(image)

        # Resize
        target_size = self.config.data.image_size
        image = cv2.resize(image, (target_size[1], target_size[0]))

        # Normalize and convert to tensor
        image = image.astype(np.float32) / 255.0
        tensor = torch.from_numpy(image).unsqueeze(0).unsqueeze(0)

        return tensor

    @torch.no_grad()
    def predict(
        self,
        image: Union[np.ndarray, torch.Tensor],
        confidence_threshold: float = 0.5,
        nms_threshold: float = 0.3,
    ) -> Dict[str, np.ndarray]:
        """
        Run inference on a single image.

        Args:
            image: Input image (numpy array or preprocessed tensor)
            confidence_threshold: Minimum confidence score
            nms_threshold: NMS IoU threshold

        Returns:
            Dictionary with:
            - 'masks': Binary masks (N, H, W)
            - 'labels': Class labels (N,)
            - 'scores': Confidence scores (N,)
            - 'boxes': Bounding boxes (N, 4)
        """
        # Preprocess if numpy array
        if isinstance(image, np.ndarray):
            tensor = self.preprocess(image)
        else:
            tensor = image

        tensor = tensor.to(self.device)

        # Run model
        predictions = self.model(tensor)
        pred = predictions[0]  # Single image

        # Filter by confidence
        keep = pred['scores'] > confidence_threshold

        masks = pred['masks'][keep].cpu().numpy()
        labels = pred['labels'][keep].cpu().numpy()
        scores = pred['scores'][keep].cpu().numpy()
        boxes = pred['boxes'][keep].cpu().numpy()

        # Apply NMS per class
        if len(masks) > 0:
            final_indices = []
            for class_id in np.unique(labels):
                class_mask = labels == class_id
                class_indices = np.where(class_mask)[0]

                if len(class_indices) > 1:
                    class_boxes = torch.from_numpy(boxes[class_indices])
                    class_scores = torch.from_numpy(scores[class_indices])
                    keep_idx = torch.ops.torchvision.nms(
                        class_boxes, class_scores, nms_threshold
                    ).numpy()
                    final_indices.extend(class_indices[keep_idx])
                else:
                    final_indices.extend(class_indices)

            final_indices = np.array(final_indices)
            masks = masks[final_indices]
            labels = labels[final_indices]
            scores = scores[final_indices]
            boxes = boxes[final_indices]

        # Resize masks to original size if available
        if hasattr(self, 'original_size'):
            resized_masks = []
            for mask in masks:
                if len(mask.shape) == 3:
                    mask = mask[labels[len(resized_masks)]]  # Select class channel
                resized = cv2.resize(
                    mask, (self.original_size[1], self.original_size[0]),
                    interpolation=cv2.INTER_LINEAR
                )
                resized_masks.append(resized > 0.5)
            masks = np.array(resized_masks) if resized_masks else masks

        return {
            'masks': masks,
            'labels': labels,
            'scores': scores,
            'boxes': boxes,
        }

    def predict_batch(
        self,
        images: List[np.ndarray],
        confidence_threshold: float = 0.5,
    ) -> List[Dict[str, np.ndarray]]:
        """Run inference on a batch of images"""
        results = []
        for image in tqdm(images, desc="Running inference"):
            result = self.predict(image, confidence_threshold)
            results.append(result)
        return results

    def predict_directory(
        self,
        image_dir: str,
        output_path: str,
        confidence_threshold: float = 0.5,
    ) -> List[Dict]:
        """
        Run inference on all images in a directory and save results.

        Args:
            image_dir: Directory containing images
            output_path: Path to save COCO format results
            confidence_threshold: Minimum confidence score

        Returns:
            List of COCO format annotations
        """
        image_dir = Path(image_dir)
        image_paths = list(image_dir.glob("*.png")) + list(image_dir.glob("*.jpg"))

        all_annotations = []

        for idx, image_path in enumerate(tqdm(image_paths, desc="Processing images")):
            image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
            if image is None:
                continue

            result = self.predict(image, confidence_threshold)

            # Convert to COCO format
            annotations = masks_to_coco_format(
                masks=torch.from_numpy(result['masks']),
                labels=torch.from_numpy(result['labels']),
                scores=torch.from_numpy(result['scores']),
                image_id=idx,
            )
            all_annotations.extend(annotations)

        # Save results
        with open(output_path, 'w') as f:
            json.dump(all_annotations, f)

        return all_annotations

    def visualize(
        self,
        image: np.ndarray,
        predictions: Dict[str, np.ndarray],
        class_names: Optional[Dict[int, str]] = None,
        alpha: float = 0.5,
    ) -> np.ndarray:
        """
        Visualize predictions on image.

        Args:
            image: Original image
            predictions: Prediction dictionary
            class_names: Optional mapping of class IDs to names
            alpha: Mask transparency

        Returns:
            Visualization image
        """
        # Convert to color if grayscale
        if len(image.shape) == 2:
            vis = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        else:
            vis = image.copy()

        # Generate colors for each class
        np.random.seed(42)
        colors = np.random.randint(0, 255, (100, 3))

        masks = predictions['masks']
        labels = predictions['labels']
        scores = predictions['scores']
        boxes = predictions['boxes']

        for i, (mask, label, score, box) in enumerate(zip(masks, labels, scores, boxes)):
            color = colors[label % len(colors)].tolist()

            # Draw mask
            mask_overlay = np.zeros_like(vis)
            mask_overlay[mask > 0.5] = color
            vis = cv2.addWeighted(vis, 1, mask_overlay, alpha, 0)

            # Draw bounding box
            x1, y1, x2, y2 = box.astype(int)
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)

            # Draw label
            label_text = class_names.get(label, f"Class {label}") if class_names else f"Class {label}"
            label_text = f"{label_text}: {score:.2f}"
            cv2.putText(
                vis, label_text, (x1, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1
            )

        return vis


def run_inference(
    checkpoint_path: str,
    image_path: str,
    output_path: Optional[str] = None,
    config: Optional[PipelineConfig] = None,
) -> Dict[str, np.ndarray]:
    """
    Convenience function for running inference on a single image.

    Args:
        checkpoint_path: Path to model checkpoint
        image_path: Path to input image
        output_path: Optional path to save visualization
        config: Pipeline configuration

    Returns:
        Prediction dictionary
    """
    inference = VesselSegmentationInference(checkpoint_path, config)

    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(f"Image not found: {image_path}")

    predictions = inference.predict(image)

    if output_path:
        vis = inference.visualize(image, predictions)
        cv2.imwrite(output_path, vis)

    return predictions


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Stage 1 Inference")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--image", type=str, help="Single image path")
    parser.add_argument("--image-dir", type=str, help="Directory of images")
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()

    inference = VesselSegmentationInference(args.checkpoint)

    if args.image:
        result = run_inference(args.checkpoint, args.image, args.output)
        print(f"Found {len(result['masks'])} vessel segments")
    elif args.image_dir:
        annotations = inference.predict_directory(
            args.image_dir, args.output, args.threshold
        )
        print(f"Saved {len(annotations)} annotations to {args.output}")
