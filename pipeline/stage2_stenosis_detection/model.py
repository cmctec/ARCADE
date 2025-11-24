"""
EfficientNet-B4 Two-Headed Model for Stenosis Detection

Architecture:
- Backbone: EfficientNet-B4 (pretrained)
- Head 1: Binary classification (stenotic vs healthy)
- Head 2: Severity grading (5 classes)
- Shared feature extractor with task-specific heads
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import efficientnet_b4, EfficientNet_B4_Weights
from typing import Dict, Tuple, Optional, List

from .heads import BinaryClassificationHead, SeverityGradingHead, AttentionHead


class StenosisDetector(nn.Module):
    """
    Two-headed CNN for stenosis detection and severity grading.

    Takes vessel segment patches from Stage 1 and:
    1. Classifies whether stenosis is present (binary)
    2. Grades the severity of stenosis (5-class)

    The model uses a shared EfficientNet-B4 backbone with
    separate classification heads for each task.
    """

    def __init__(
        self,
        backbone: str = "efficientnet_b4",
        pretrained: bool = True,
        in_channels: int = 1,
        num_severity_classes: int = 5,
        hidden_dim: int = 512,
        dropout_rate: float = 0.3,
        use_attention: bool = True,
    ):
        super().__init__()
        self.use_attention = use_attention

        # Load backbone
        if backbone == "efficientnet_b4":
            weights = EfficientNet_B4_Weights.IMAGENET1K_V1 if pretrained else None
            self.backbone = efficientnet_b4(weights=weights)
            self.feature_dim = 1792  # EfficientNet-B4 final feature dimension
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")

        # Modify first conv for grayscale input
        original_conv = self.backbone.features[0][0]
        self.backbone.features[0][0] = nn.Conv2d(
            in_channels, original_conv.out_channels,
            kernel_size=original_conv.kernel_size,
            stride=original_conv.stride,
            padding=original_conv.padding,
            bias=False
        )

        if pretrained and in_channels == 1:
            # Average RGB weights for grayscale
            with torch.no_grad():
                self.backbone.features[0][0].weight.copy_(
                    original_conv.weight.mean(dim=1, keepdim=True)
                )

        # Remove original classifier
        self.backbone.classifier = nn.Identity()

        # Global average pooling
        self.gap = nn.AdaptiveAvgPool2d(1)

        # Binary classification head (stenotic vs healthy)
        self.binary_head = BinaryClassificationHead(
            in_features=self.feature_dim,
            hidden_dim=hidden_dim,
            dropout_rate=dropout_rate,
        )

        # Severity grading head
        self.severity_head = SeverityGradingHead(
            in_features=self.feature_dim,
            num_classes=num_severity_classes,
            hidden_dim=hidden_dim,
            dropout_rate=dropout_rate,
        )

        # Optional attention mechanism
        if use_attention:
            self.attention = nn.Sequential(
                nn.Conv2d(self.feature_dim, 256, kernel_size=1),
                nn.BatchNorm2d(256),
                nn.ReLU(inplace=True),
                nn.Conv2d(256, 1, kernel_size=1),
                nn.Sigmoid(),
            )

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract features using the backbone"""
        return self.backbone.features(x)

    def forward(
        self,
        x: torch.Tensor,
        return_attention: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass.

        Args:
            x: Input vessel segment patches (B, C, H, W)
            return_attention: If True, return attention maps

        Returns:
            Dictionary with:
            - 'binary_logits': Binary classification logits (B, 2)
            - 'severity_logits': Severity classification logits (B, num_classes)
            - 'attention_map': Optional attention map (B, 1, H', W')
        """
        # Extract features
        features = self.extract_features(x)  # (B, C, H', W')

        # Apply attention if enabled
        if self.use_attention:
            attention_map = self.attention(features)
            attended_features = features * attention_map
            pooled = self.gap(attended_features).flatten(1)
        else:
            attention_map = None
            pooled = self.gap(features).flatten(1)

        # Classification heads
        binary_logits = self.binary_head(pooled)
        severity_logits = self.severity_head(pooled)

        output = {
            'binary_logits': binary_logits,
            'severity_logits': severity_logits,
        }

        if return_attention and attention_map is not None:
            output['attention_map'] = attention_map

        return output

    def predict(
        self,
        x: torch.Tensor,
        threshold: float = 0.5,
    ) -> Dict[str, torch.Tensor]:
        """
        Generate predictions with probabilities.

        Args:
            x: Input patches
            threshold: Threshold for binary classification

        Returns:
            Dictionary with predictions and probabilities
        """
        output = self.forward(x)

        binary_probs = F.softmax(output['binary_logits'], dim=1)
        severity_probs = F.softmax(output['severity_logits'], dim=1)

        binary_pred = (binary_probs[:, 1] > threshold).long()
        severity_pred = severity_probs.argmax(dim=1)

        # Set severity to 0 (healthy) if binary predicts healthy
        severity_pred = severity_pred * binary_pred

        return {
            'is_stenotic': binary_pred,
            'stenotic_prob': binary_probs[:, 1],
            'severity_class': severity_pred,
            'severity_probs': severity_probs,
        }


class MultiTaskLoss(nn.Module):
    """
    Multi-task loss for stenosis detection.

    Combines:
    - Binary cross-entropy for stenosis detection
    - Cross-entropy for severity grading
    - Optional focal loss for class imbalance
    """

    def __init__(
        self,
        binary_weight: float = 1.0,
        severity_weight: float = 0.5,
        binary_class_weights: Optional[torch.Tensor] = None,
        severity_class_weights: Optional[torch.Tensor] = None,
        use_focal_loss: bool = True,
        focal_gamma: float = 2.0,
    ):
        super().__init__()
        self.binary_weight = binary_weight
        self.severity_weight = severity_weight
        self.use_focal_loss = use_focal_loss
        self.focal_gamma = focal_gamma

        # Register class weights
        if binary_class_weights is not None:
            self.register_buffer('binary_class_weights', binary_class_weights)
        else:
            self.binary_class_weights = None

        if severity_class_weights is not None:
            self.register_buffer('severity_class_weights', severity_class_weights)
        else:
            self.severity_class_weights = None

    def focal_loss(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        weights: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute focal loss for better handling of class imbalance"""
        ce_loss = F.cross_entropy(logits, targets, weight=weights, reduction='none')
        probs = F.softmax(logits, dim=1)
        pt = probs.gather(1, targets.unsqueeze(1)).squeeze(1)
        focal_weight = (1 - pt) ** self.focal_gamma
        return (focal_weight * ce_loss).mean()

    def forward(
        self,
        predictions: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        """
        Compute multi-task loss.

        Args:
            predictions: Model output dict
            targets: Target dict with 'binary_labels' and 'severity_labels'

        Returns:
            Dictionary with individual and total losses
        """
        binary_logits = predictions['binary_logits']
        severity_logits = predictions['severity_logits']
        binary_labels = targets['binary_labels']
        severity_labels = targets['severity_labels']

        # Binary classification loss
        if self.use_focal_loss:
            binary_loss = self.focal_loss(
                binary_logits, binary_labels, self.binary_class_weights
            )
        else:
            binary_loss = F.cross_entropy(
                binary_logits, binary_labels, weight=self.binary_class_weights
            )

        # Severity grading loss (only for stenotic samples)
        stenotic_mask = binary_labels == 1
        if stenotic_mask.sum() > 0:
            if self.use_focal_loss:
                severity_loss = self.focal_loss(
                    severity_logits[stenotic_mask],
                    severity_labels[stenotic_mask],
                    self.severity_class_weights,
                )
            else:
                severity_loss = F.cross_entropy(
                    severity_logits[stenotic_mask],
                    severity_labels[stenotic_mask],
                    weight=self.severity_class_weights,
                )
        else:
            severity_loss = torch.tensor(0.0, device=binary_logits.device)

        # Total loss
        total_loss = (
            self.binary_weight * binary_loss +
            self.severity_weight * severity_loss
        )

        return {
            'total_loss': total_loss,
            'binary_loss': binary_loss,
            'severity_loss': severity_loss,
        }


class StenosisDetectorWithSegmentation(nn.Module):
    """
    Extended stenosis detector that also outputs segmentation masks.

    Useful for localizing the exact position of stenosis within
    the vessel segment.
    """

    def __init__(
        self,
        backbone: str = "efficientnet_b4",
        pretrained: bool = True,
        in_channels: int = 1,
        num_severity_classes: int = 5,
    ):
        super().__init__()

        # Base detector
        self.detector = StenosisDetector(
            backbone=backbone,
            pretrained=pretrained,
            in_channels=in_channels,
            num_severity_classes=num_severity_classes,
        )

        # Segmentation decoder
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(1792, 512, kernel_size=2, stride=2),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 1, kernel_size=1),
        )

    def forward(
        self,
        x: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Forward pass with segmentation"""
        # Get features
        features = self.detector.extract_features(x)

        # Classification
        output = self.detector(x)

        # Segmentation
        seg_mask = self.decoder(features)
        seg_mask = F.interpolate(seg_mask, size=x.shape[-2:], mode='bilinear', align_corners=False)
        output['segmentation_mask'] = seg_mask

        return output
