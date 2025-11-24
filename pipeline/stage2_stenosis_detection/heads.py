"""
Classification Heads for Stenosis Detection

Two-headed architecture:
- Head 1: Binary classification (stenotic vs healthy)
- Head 2: Severity grading (healthy, mild, moderate, severe, occluded)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional


class BinaryClassificationHead(nn.Module):
    """
    Binary classification head for stenosis detection.

    Predicts whether a vessel segment contains stenosis (stenotic vs healthy).
    """

    def __init__(
        self,
        in_features: int,
        hidden_dim: int = 512,
        dropout_rate: float = 0.3,
    ):
        super().__init__()

        self.classifier = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim // 2, 2),  # Binary: stenotic vs healthy
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Feature tensor (B, in_features)

        Returns:
            Logits tensor (B, 2)
        """
        return self.classifier(x)


class SeverityGradingHead(nn.Module):
    """
    Severity grading head for stenosis classification.

    Predicts stenosis severity:
    - 0: Healthy (no stenosis)
    - 1: Mild (1-49% stenosis)
    - 2: Moderate (50-69% stenosis)
    - 3: Severe (70-99% stenosis)
    - 4: Occluded (100% stenosis / total occlusion)
    """

    def __init__(
        self,
        in_features: int,
        num_classes: int = 5,
        hidden_dim: int = 512,
        dropout_rate: float = 0.3,
    ):
        super().__init__()
        self.num_classes = num_classes

        self.classifier = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim // 2, num_classes),
        )

        # Ordinal regression layer (optional, for better severity ordering)
        self.ordinal_layer = nn.Sequential(
            nn.Linear(in_features, hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim // 2, num_classes - 1),  # K-1 cumulative probabilities
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(
        self,
        x: torch.Tensor,
        use_ordinal: bool = False,
    ) -> torch.Tensor:
        """
        Args:
            x: Feature tensor (B, in_features)
            use_ordinal: If True, use ordinal regression

        Returns:
            Logits tensor (B, num_classes)
        """
        if use_ordinal:
            # Ordinal regression: predict cumulative probabilities
            cumulative_logits = self.ordinal_layer(x)
            # Convert to class probabilities
            cumulative_probs = torch.sigmoid(cumulative_logits)
            # P(Y > k) -> P(Y = k)
            probs = torch.zeros(x.size(0), self.num_classes, device=x.device)
            probs[:, 0] = 1 - cumulative_probs[:, 0]
            for k in range(1, self.num_classes - 1):
                probs[:, k] = cumulative_probs[:, k - 1] - cumulative_probs[:, k]
            probs[:, -1] = cumulative_probs[:, -1]
            return probs
        else:
            return self.classifier(x)


class AttentionHead(nn.Module):
    """
    Attention-based classification head.

    Uses spatial attention to focus on relevant regions of the feature map
    before classification.
    """

    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        hidden_dim: int = 256,
    ):
        super().__init__()

        # Spatial attention
        self.attention = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, kernel_size=1),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, 1, kernel_size=1),
            nn.Sigmoid(),
        )

        # Global average pooling + classifier
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Linear(in_channels, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: Feature map (B, C, H, W)

        Returns:
            logits: Classification logits (B, num_classes)
            attention_map: Spatial attention weights (B, 1, H, W)
        """
        # Compute attention
        attention_map = self.attention(x)

        # Apply attention
        attended = x * attention_map

        # Global pooling and classify
        pooled = self.gap(attended).flatten(1)
        logits = self.classifier(pooled)

        return logits, attention_map


class MultiScaleHead(nn.Module):
    """
    Multi-scale classification head.

    Processes features at multiple scales for better detection
    of stenosis at different sizes.
    """

    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        scales: Tuple[int, ...] = (1, 2, 4),
    ):
        super().__init__()
        self.scales = scales

        # Multi-scale pooling
        self.pools = nn.ModuleList([
            nn.AdaptiveAvgPool2d(s) for s in scales
        ])

        # Feature dimension after concatenation
        total_features = sum(s * s for s in scales) * in_channels

        # Classifier
        self.classifier = nn.Sequential(
            nn.Linear(total_features, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Feature map (B, C, H, W)

        Returns:
            logits: Classification logits (B, num_classes)
        """
        # Multi-scale pooling
        pooled_features = []
        for pool in self.pools:
            pooled = pool(x).flatten(1)
            pooled_features.append(pooled)

        # Concatenate and classify
        features = torch.cat(pooled_features, dim=1)
        return self.classifier(features)
