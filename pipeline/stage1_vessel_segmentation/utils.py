"""
Utility functions for Stage 1: Vessel Segmentation

Includes:
- Data loading and preprocessing
- Augmentation pipelines
- COCO format handling
- Evaluation metrics
"""

import json
import numpy as np
import cv2
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Dict, List, Tuple, Optional, Any
from pathlib import Path
import albumentations as A
from albumentations.pytorch import ToTensorV2
from pycocotools import mask as mask_utils


class VesselSegmentationDataset(Dataset):
    """
    Dataset for coronary vessel instance segmentation.

    Loads images and COCO-format annotations with support for
    data augmentation and preprocessing.
    """

    def __init__(
        self,
        images_dir: str,
        annotations_path: str,
        transform: Optional[A.Compose] = None,
        use_clahe: bool = True,
        clahe_clip_limit: float = 2.0,
    ):
        self.images_dir = Path(images_dir)
        self.transform = transform
        self.use_clahe = use_clahe

        if use_clahe:
            self.clahe = cv2.createCLAHE(
                clipLimit=clahe_clip_limit,
                tileGridSize=(8, 8)
            )

        # Load COCO annotations
        with open(annotations_path, 'r') as f:
            self.coco_data = json.load(f)

        # Build image index
        self.images = {img['id']: img for img in self.coco_data['images']}
        self.image_ids = list(self.images.keys())

        # Build annotation index (image_id -> list of annotations)
        self.annotations = {}
        for ann in self.coco_data.get('annotations', []):
            img_id = ann['image_id']
            if img_id not in self.annotations:
                self.annotations[img_id] = []
            self.annotations[img_id].append(ann)

        # Category mapping
        self.categories = {cat['id']: cat['name'] for cat in self.coco_data['categories']}

    def __len__(self) -> int:
        return len(self.image_ids)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        image_id = self.image_ids[idx]
        image_info = self.images[image_id]

        # Load image
        image_path = self.images_dir / image_info['file_name']
        image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)

        if image is None:
            raise FileNotFoundError(f"Image not found: {image_path}")

        # Apply CLAHE
        if self.use_clahe:
            image = self.clahe.apply(image)

        # Normalize to [0, 1]
        image = image.astype(np.float32) / 255.0

        # Get annotations
        anns = self.annotations.get(image_id, [])

        boxes = []
        labels = []
        masks = []

        for ann in anns:
            # Get bounding box
            if 'bbox' in ann:
                x, y, w, h = ann['bbox']
                boxes.append([x, y, x + w, y + h])

            # Get category
            labels.append(ann['category_id'])

            # Get mask from segmentation
            if 'segmentation' in ann:
                mask = self._decode_segmentation(
                    ann['segmentation'],
                    image_info['height'],
                    image_info['width']
                )
                masks.append(mask)

        # Convert to arrays
        boxes = np.array(boxes, dtype=np.float32) if boxes else np.zeros((0, 4), dtype=np.float32)
        labels = np.array(labels, dtype=np.int64) if labels else np.zeros((0,), dtype=np.int64)
        masks = np.stack(masks, axis=0) if masks else np.zeros((0, image.shape[0], image.shape[1]), dtype=np.uint8)

        # Apply augmentations
        if self.transform:
            transformed = self.transform(
                image=image,
                masks=list(masks),
                bboxes=boxes.tolist(),
                labels=labels.tolist(),
            )
            image = transformed['image']
            masks = np.stack(transformed['masks'], axis=0) if transformed['masks'] else masks
            boxes = np.array(transformed['bboxes'], dtype=np.float32) if transformed['bboxes'] else boxes
            labels = np.array(transformed['labels'], dtype=np.int64) if transformed['labels'] else labels
        else:
            # Convert to tensor
            image = torch.from_numpy(image).unsqueeze(0)

        # Prepare target dict
        target = {
            'boxes': torch.from_numpy(boxes),
            'labels': torch.from_numpy(labels),
            'masks': torch.from_numpy(masks),
            'image_id': torch.tensor([image_id]),
        }

        return image, target

    def _decode_segmentation(
        self,
        segmentation: Any,
        height: int,
        width: int,
    ) -> np.ndarray:
        """Decode COCO segmentation format to binary mask"""
        if isinstance(segmentation, dict):
            # RLE format
            return mask_utils.decode(segmentation)
        elif isinstance(segmentation, list):
            # Polygon format
            mask = np.zeros((height, width), dtype=np.uint8)
            for polygon in segmentation:
                pts = np.array(polygon).reshape(-1, 2).astype(np.int32)
                cv2.fillPoly(mask, [pts], 1)
            return mask
        else:
            return np.zeros((height, width), dtype=np.uint8)


def get_train_transforms(image_size: Tuple[int, int] = (512, 512)) -> A.Compose:
    """Get training augmentation pipeline"""
    return A.Compose([
        A.Resize(height=image_size[0], width=image_size[1]),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.ShiftScaleRotate(
            shift_limit=0.1,
            scale_limit=0.1,
            rotate_limit=15,
            border_mode=cv2.BORDER_CONSTANT,
            p=0.5,
        ),
        A.GridDistortion(num_steps=5, distort_limit=0.3, p=0.3),
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.3),
        ToTensorV2(),
    ], bbox_params=A.BboxParams(
        format='pascal_voc',
        label_fields=['labels'],
        min_visibility=0.3,
    ))


def get_val_transforms(image_size: Tuple[int, int] = (512, 512)) -> A.Compose:
    """Get validation transform pipeline (no augmentation)"""
    return A.Compose([
        A.Resize(height=image_size[0], width=image_size[1]),
        ToTensorV2(),
    ], bbox_params=A.BboxParams(
        format='pascal_voc',
        label_fields=['labels'],
    ))


def collate_fn(batch: List[Tuple[torch.Tensor, Dict]]) -> Tuple[torch.Tensor, List[Dict]]:
    """Custom collate function for instance segmentation"""
    images = torch.stack([item[0] for item in batch], dim=0)
    targets = [item[1] for item in batch]
    return images, targets


def create_dataloaders(
    train_images_dir: str,
    train_annotations: str,
    val_images_dir: str,
    val_annotations: str,
    batch_size: int = 2,
    num_workers: int = 4,
    image_size: Tuple[int, int] = (512, 512),
) -> Tuple[DataLoader, DataLoader]:
    """Create training and validation dataloaders"""

    train_dataset = VesselSegmentationDataset(
        images_dir=train_images_dir,
        annotations_path=train_annotations,
        transform=get_train_transforms(image_size),
    )

    val_dataset = VesselSegmentationDataset(
        images_dir=val_images_dir,
        annotations_path=val_annotations,
        transform=get_val_transforms(image_size),
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True,
    )

    return train_loader, val_loader


def compute_iou(mask1: np.ndarray, mask2: np.ndarray) -> float:
    """Compute Intersection over Union between two binary masks"""
    intersection = np.logical_and(mask1, mask2).sum()
    union = np.logical_or(mask1, mask2).sum()
    return intersection / (union + 1e-6)


def compute_map(
    predictions: List[Dict],
    targets: List[Dict],
    iou_thresholds: List[float] = [0.5, 0.75],
) -> Dict[str, float]:
    """
    Compute mean Average Precision for instance segmentation.

    Args:
        predictions: List of prediction dicts with 'masks', 'labels', 'scores'
        targets: List of target dicts with 'masks', 'labels'
        iou_thresholds: IoU thresholds for AP calculation

    Returns:
        Dictionary with AP at each threshold and mAP
    """
    results = {}

    for iou_thresh in iou_thresholds:
        aps = []

        for pred, target in zip(predictions, targets):
            if pred['masks'].shape[0] == 0 or target['masks'].shape[0] == 0:
                continue

            # Sort predictions by score
            sorted_idx = pred['scores'].argsort(descending=True)
            pred_masks = pred['masks'][sorted_idx].numpy()
            pred_labels = pred['labels'][sorted_idx].numpy()

            gt_masks = target['masks'].numpy()
            gt_labels = target['labels'].numpy()

            # Match predictions to ground truth
            matched = np.zeros(len(gt_masks), dtype=bool)
            tps = []
            fps = []

            for pm, pl in zip(pred_masks, pred_labels):
                best_iou = 0
                best_idx = -1

                for j, (gm, gl) in enumerate(zip(gt_masks, gt_labels)):
                    if matched[j] or pl != gl:
                        continue
                    iou = compute_iou(pm > 0.5, gm)
                    if iou > best_iou:
                        best_iou = iou
                        best_idx = j

                if best_iou >= iou_thresh:
                    tps.append(1)
                    fps.append(0)
                    matched[best_idx] = True
                else:
                    tps.append(0)
                    fps.append(1)

            if tps:
                tps = np.cumsum(tps)
                fps = np.cumsum(fps)
                precision = tps / (tps + fps)
                recall = tps / len(gt_masks)

                # Compute AP using 11-point interpolation
                ap = 0
                for t in np.linspace(0, 1, 11):
                    p = precision[recall >= t].max() if (recall >= t).any() else 0
                    ap += p / 11
                aps.append(ap)

        results[f'AP@{iou_thresh}'] = np.mean(aps) if aps else 0.0

    results['mAP'] = np.mean(list(results.values()))
    return results


def masks_to_coco_format(
    masks: torch.Tensor,
    labels: torch.Tensor,
    scores: torch.Tensor,
    image_id: int,
) -> List[Dict]:
    """Convert model predictions to COCO annotation format"""
    annotations = []

    for i in range(masks.shape[0]):
        mask = masks[i].numpy() > 0.5

        # Encode mask as RLE
        rle = mask_utils.encode(np.asfortranarray(mask.astype(np.uint8)))
        rle['counts'] = rle['counts'].decode('utf-8')

        # Get bounding box
        ys, xs = np.where(mask)
        if len(xs) > 0:
            bbox = [int(xs.min()), int(ys.min()), int(xs.max() - xs.min()), int(ys.max() - ys.min())]
        else:
            bbox = [0, 0, 0, 0]

        annotations.append({
            'image_id': image_id,
            'category_id': int(labels[i]),
            'segmentation': rle,
            'bbox': bbox,
            'score': float(scores[i]),
            'area': int(mask.sum()),
        })

    return annotations
