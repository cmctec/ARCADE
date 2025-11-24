"""
Utility functions for Stage 2: Stenosis Detection

Includes:
- Dataset for stenosis classification
- Patch extraction from vessel segments
- Data augmentation for classification
- Evaluation metrics
"""

import numpy as np
import cv2
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Dict, List, Tuple, Optional
from pathlib import Path
import json
import albumentations as A
from albumentations.pytorch import ToTensorV2
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score, classification_report
)


class StenosisDataset(Dataset):
    """
    Dataset for stenosis classification.

    Loads vessel segment patches with stenosis labels and severity grades.
    """

    def __init__(
        self,
        patches_dir: str,
        annotations_path: str,
        transform: Optional[A.Compose] = None,
        use_clahe: bool = True,
    ):
        self.patches_dir = Path(patches_dir)
        self.transform = transform
        self.use_clahe = use_clahe

        if use_clahe:
            self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

        # Load annotations
        with open(annotations_path, 'r') as f:
            self.annotations = json.load(f)

        self.samples = list(self.annotations.items())

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        patch_name, annotation = self.samples[idx]

        # Load patch image
        patch_path = self.patches_dir / patch_name
        image = cv2.imread(str(patch_path), cv2.IMREAD_GRAYSCALE)

        if image is None:
            # Return a dummy sample if image not found
            image = np.zeros((224, 224), dtype=np.uint8)

        # Apply CLAHE
        if self.use_clahe:
            image = self.clahe.apply(image)

        # Normalize to [0, 1]
        image = image.astype(np.float32) / 255.0

        # Apply augmentations
        if self.transform:
            transformed = self.transform(image=image)
            image = transformed['image']
        else:
            image = torch.from_numpy(image).unsqueeze(0)

        # Extract labels
        is_stenotic = annotation.get('is_stenotic', 0)
        severity = annotation.get('severity', 0)
        vessel_class = annotation.get('vessel_class', 0)

        targets = {
            'binary_labels': torch.tensor(is_stenotic, dtype=torch.long),
            'severity_labels': torch.tensor(severity, dtype=torch.long),
            'vessel_class': torch.tensor(vessel_class, dtype=torch.long),
        }

        return image, targets


class PatchExtractor:
    """
    Extract vessel segment patches from full images using Stage 1 predictions.
    """

    def __init__(
        self,
        output_size: Tuple[int, int] = (224, 224),
        padding: int = 20,
    ):
        self.output_size = output_size
        self.padding = padding

    def extract_patches(
        self,
        image: np.ndarray,
        masks: np.ndarray,
        boxes: np.ndarray,
        labels: np.ndarray,
    ) -> List[Dict]:
        """
        Extract patches for each detected vessel segment.

        Args:
            image: Full image (H, W)
            masks: Segmentation masks (N, H, W)
            boxes: Bounding boxes (N, 4)
            labels: Vessel class labels (N,)

        Returns:
            List of patch dictionaries
        """
        patches = []

        for i, (mask, box, label) in enumerate(zip(masks, boxes, labels)):
            # Get bounding box with padding
            x1, y1, x2, y2 = box.astype(int)
            x1 = max(0, x1 - self.padding)
            y1 = max(0, y1 - self.padding)
            x2 = min(image.shape[1], x2 + self.padding)
            y2 = min(image.shape[0], y2 + self.padding)

            # Extract patch
            patch = image[y1:y2, x1:x2].copy()

            # Apply mask (optional: focus on vessel region)
            patch_mask = mask[y1:y2, x1:x2]

            # Resize to output size
            patch = cv2.resize(patch, self.output_size)
            patch_mask = cv2.resize(patch_mask.astype(np.float32), self.output_size)

            patches.append({
                'patch': patch,
                'mask': patch_mask,
                'vessel_class': label,
                'bbox': [x1, y1, x2, y2],
                'index': i,
            })

        return patches

    def extract_from_predictions(
        self,
        image: np.ndarray,
        stage1_predictions: Dict,
    ) -> List[Dict]:
        """Extract patches using Stage 1 predictions"""
        return self.extract_patches(
            image,
            stage1_predictions['masks'],
            stage1_predictions['boxes'],
            stage1_predictions['labels'],
        )


def get_train_transforms(image_size: Tuple[int, int] = (224, 224)) -> A.Compose:
    """Training augmentation pipeline for stenosis classification"""
    return A.Compose([
        A.Resize(height=image_size[0], width=image_size[1]),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.Rotate(limit=15, p=0.5),
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.3),
        A.GaussNoise(var_limit=(5, 25), p=0.3),
        A.GaussianBlur(blur_limit=3, p=0.2),
        ToTensorV2(),
    ])


def get_val_transforms(image_size: Tuple[int, int] = (224, 224)) -> A.Compose:
    """Validation transform pipeline"""
    return A.Compose([
        A.Resize(height=image_size[0], width=image_size[1]),
        ToTensorV2(),
    ])


def create_dataloaders(
    train_patches_dir: str,
    train_annotations: str,
    val_patches_dir: str,
    val_annotations: str,
    batch_size: int = 32,
    num_workers: int = 4,
    image_size: Tuple[int, int] = (224, 224),
) -> Tuple[DataLoader, DataLoader]:
    """Create training and validation dataloaders"""

    train_dataset = StenosisDataset(
        patches_dir=train_patches_dir,
        annotations_path=train_annotations,
        transform=get_train_transforms(image_size),
    )

    val_dataset = StenosisDataset(
        patches_dir=val_patches_dir,
        annotations_path=val_annotations,
        transform=get_val_transforms(image_size),
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    return train_loader, val_loader


def compute_metrics(
    predictions: Dict[str, np.ndarray],
    targets: Dict[str, np.ndarray],
) -> Dict[str, float]:
    """
    Compute evaluation metrics for stenosis detection.

    Args:
        predictions: Dictionary with 'is_stenotic' and 'severity_class'
        targets: Dictionary with 'binary_labels' and 'severity_labels'

    Returns:
        Dictionary of metrics
    """
    metrics = {}

    # Binary classification metrics
    binary_pred = predictions['is_stenotic']
    binary_true = targets['binary_labels']

    metrics['binary_accuracy'] = accuracy_score(binary_true, binary_pred)
    metrics['binary_precision'] = precision_score(binary_true, binary_pred, zero_division=0)
    metrics['binary_recall'] = recall_score(binary_true, binary_pred, zero_division=0)
    metrics['binary_f1'] = f1_score(binary_true, binary_pred, zero_division=0)

    if 'stenotic_prob' in predictions:
        try:
            metrics['binary_auc'] = roc_auc_score(binary_true, predictions['stenotic_prob'])
        except ValueError:
            metrics['binary_auc'] = 0.0

    # Severity grading metrics (only for stenotic samples)
    stenotic_mask = binary_true == 1
    if stenotic_mask.sum() > 0:
        severity_pred = predictions['severity_class'][stenotic_mask]
        severity_true = targets['severity_labels'][stenotic_mask]

        metrics['severity_accuracy'] = accuracy_score(severity_true, severity_pred)
        metrics['severity_f1_macro'] = f1_score(
            severity_true, severity_pred, average='macro', zero_division=0
        )
        metrics['severity_f1_weighted'] = f1_score(
            severity_true, severity_pred, average='weighted', zero_division=0
        )
    else:
        metrics['severity_accuracy'] = 0.0
        metrics['severity_f1_macro'] = 0.0
        metrics['severity_f1_weighted'] = 0.0

    return metrics


def compute_confusion_matrices(
    predictions: Dict[str, np.ndarray],
    targets: Dict[str, np.ndarray],
) -> Dict[str, np.ndarray]:
    """Compute confusion matrices for binary and severity classification"""
    return {
        'binary_cm': confusion_matrix(
            targets['binary_labels'],
            predictions['is_stenotic'],
        ),
        'severity_cm': confusion_matrix(
            targets['severity_labels'],
            predictions['severity_class'],
        ),
    }


def generate_classification_report(
    predictions: Dict[str, np.ndarray],
    targets: Dict[str, np.ndarray],
    severity_names: List[str] = ['Healthy', 'Mild', 'Moderate', 'Severe', 'Occluded'],
) -> str:
    """Generate detailed classification report"""
    report = "=" * 60 + "\n"
    report += "STENOSIS DETECTION REPORT\n"
    report += "=" * 60 + "\n\n"

    # Binary classification
    report += "Binary Classification (Stenotic vs Healthy)\n"
    report += "-" * 40 + "\n"
    report += classification_report(
        targets['binary_labels'],
        predictions['is_stenotic'],
        target_names=['Healthy', 'Stenotic'],
    )
    report += "\n"

    # Severity grading
    report += "Severity Grading\n"
    report += "-" * 40 + "\n"
    report += classification_report(
        targets['severity_labels'],
        predictions['severity_class'],
        target_names=severity_names,
        zero_division=0,
    )

    return report
