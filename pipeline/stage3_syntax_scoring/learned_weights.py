"""
Learned Weight Network for SYNTAX Scoring

Neural network that learns to refine SYNTAX score weights based on:
- Image features
- Lesion patterns
- Historical outcomes
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional


class LearnedWeightNetwork(nn.Module):
    """
    Neural network for learning refined SYNTAX score weights.

    Takes as input:
    - Rule-based SYNTAX score components
    - Image-derived features (from Stage 1 & 2)
    - Lesion characteristics

    Outputs:
    - Refined segment weights
    - Adjusted severity multipliers
    - Risk prediction
    """

    def __init__(
        self,
        input_dim: int = 64,
        hidden_dims: List[int] = [128, 64, 32],
        num_vessel_classes: int = 26,
        dropout_rate: float = 0.2,
    ):
        super().__init__()
        self.num_vessel_classes = num_vessel_classes

        # Vessel-specific weight refinement network
        self.vessel_encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dims[0]),
            nn.BatchNorm1d(hidden_dims[0]),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
        )

        # Lesion context encoder
        self.lesion_encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dims[0]),
            nn.BatchNorm1d(hidden_dims[0]),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
        )

        # Feature fusion
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dims[0] * 2, hidden_dims[1]),
            nn.BatchNorm1d(hidden_dims[1]),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dims[1], hidden_dims[2]),
            nn.BatchNorm1d(hidden_dims[2]),
            nn.ReLU(inplace=True),
        )

        # Weight refinement heads
        self.segment_weight_head = nn.Linear(hidden_dims[2], num_vessel_classes)
        self.severity_weight_head = nn.Linear(hidden_dims[2], 5)  # 5 severity levels
        self.risk_head = nn.Linear(hidden_dims[2], 1)

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        """Initialize network weights"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(
        self,
        vessel_features: torch.Tensor,
        lesion_features: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass.

        Args:
            vessel_features: Features for each vessel segment (B, input_dim)
            lesion_features: Features for each lesion (B, input_dim)

        Returns:
            Dictionary with refined weights and risk prediction
        """
        # Encode inputs
        vessel_encoded = self.vessel_encoder(vessel_features)
        lesion_encoded = self.lesion_encoder(lesion_features)

        # Fuse features
        fused = torch.cat([vessel_encoded, lesion_encoded], dim=1)
        features = self.fusion(fused)

        # Predict refined weights
        segment_weights = torch.sigmoid(self.segment_weight_head(features))  # [0, 1]
        severity_weights = torch.sigmoid(self.severity_weight_head(features))  # [0, 1]
        risk_score = self.risk_head(features)

        return {
            'segment_weights': segment_weights,
            'severity_weights': severity_weights,
            'risk_score': risk_score,
        }


class AttentionWeightNetwork(nn.Module):
    """
    Attention-based weight refinement network.

    Uses attention mechanisms to focus on the most critical
    lesions and vessel segments for SYNTAX scoring.
    """

    def __init__(
        self,
        feature_dim: int = 256,
        num_heads: int = 4,
        dropout_rate: float = 0.2,
    ):
        super().__init__()

        # Multi-head self-attention for lesions
        self.lesion_attention = nn.MultiheadAttention(
            embed_dim=feature_dim,
            num_heads=num_heads,
            dropout=dropout_rate,
            batch_first=True,
        )

        # Cross-attention between vessels and lesions
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=feature_dim,
            num_heads=num_heads,
            dropout=dropout_rate,
            batch_first=True,
        )

        # Output projection
        self.output_proj = nn.Sequential(
            nn.Linear(feature_dim, feature_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(feature_dim // 2, 1),
        )

    def forward(
        self,
        vessel_features: torch.Tensor,
        lesion_features: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass with attention.

        Args:
            vessel_features: (B, num_vessels, feature_dim)
            lesion_features: (B, num_lesions, feature_dim)

        Returns:
            refined_weights: (B, num_vessels)
            attention_weights: (B, num_vessels, num_lesions)
        """
        # Self-attention on lesions
        lesion_attn, _ = self.lesion_attention(
            lesion_features, lesion_features, lesion_features
        )

        # Cross-attention: vessels attend to lesions
        vessel_attn, attn_weights = self.cross_attention(
            vessel_features, lesion_attn, lesion_attn
        )

        # Project to weights
        refined_weights = self.output_proj(vessel_attn).squeeze(-1)
        refined_weights = torch.sigmoid(refined_weights)

        return refined_weights, attn_weights


class FeatureExtractor(nn.Module):
    """
    Extract features from pipeline outputs for learned weight network.
    """

    def __init__(
        self,
        output_dim: int = 64,
    ):
        super().__init__()

        # Vessel segment feature encoder
        self.vessel_encoder = nn.Sequential(
            nn.Linear(10, 32),  # vessel_class, mask_area, bbox_size, etc.
            nn.ReLU(inplace=True),
            nn.Linear(32, output_dim),
        )

        # Lesion feature encoder
        self.lesion_encoder = nn.Sequential(
            nn.Linear(8, 32),  # severity, length, location features
            nn.ReLU(inplace=True),
            nn.Linear(32, output_dim),
        )

    def extract_vessel_features(
        self,
        stage1_outputs: Dict,
    ) -> torch.Tensor:
        """
        Extract features from Stage 1 outputs.

        Args:
            stage1_outputs: Vessel segmentation results

        Returns:
            Feature tensor (N, output_dim)
        """
        features = []

        masks = stage1_outputs.get('masks', [])
        boxes = stage1_outputs.get('boxes', [])
        labels = stage1_outputs.get('labels', [])
        scores = stage1_outputs.get('scores', [])

        for mask, box, label, score in zip(masks, boxes, labels, scores):
            # Compute geometric features
            mask_area = mask.sum() if isinstance(mask, torch.Tensor) else mask.sum()
            bbox_width = box[2] - box[0]
            bbox_height = box[3] - box[1]
            bbox_area = bbox_width * bbox_height
            aspect_ratio = bbox_width / (bbox_height + 1e-6)
            solidity = mask_area / (bbox_area + 1e-6)

            # Position features (normalized)
            center_x = (box[0] + box[2]) / 2 / 512
            center_y = (box[1] + box[3]) / 2 / 512

            feat = torch.tensor([
                float(label),
                float(score),
                float(mask_area) / (512 * 512),
                float(bbox_width) / 512,
                float(bbox_height) / 512,
                float(aspect_ratio),
                float(solidity),
                float(center_x),
                float(center_y),
                1.0,  # placeholder
            ], dtype=torch.float32)

            features.append(feat)

        if features:
            features = torch.stack(features)
            return self.vessel_encoder(features)
        else:
            return torch.zeros((0, 64), dtype=torch.float32)

    def extract_lesion_features(
        self,
        stage2_outputs: Dict,
        lesion_characteristics: List,
    ) -> torch.Tensor:
        """
        Extract features from Stage 2 outputs and lesion characteristics.

        Args:
            stage2_outputs: Stenosis detection results
            lesion_characteristics: List of lesion characteristics

        Returns:
            Feature tensor (N, output_dim)
        """
        features = []

        severities = stage2_outputs.get('severity_classes', [])
        stenotic_probs = stage2_outputs.get('stenotic_probs', [])

        for i, lesion in enumerate(lesion_characteristics):
            severity = severities[i] if i < len(severities) else 0
            prob = stenotic_probs[i] if i < len(stenotic_probs) else 0.0

            feat = torch.tensor([
                float(severity),
                float(prob),
                float(lesion.length),
                float(lesion.is_total_occlusion),
                float(lesion.is_bifurcation),
                float(lesion.is_trifurcation),
                float(lesion.is_ostial),
                float(lesion.is_calcified),
            ], dtype=torch.float32)

            features.append(feat)

        if features:
            features = torch.stack(features)
            return self.lesion_encoder(features)
        else:
            return torch.zeros((0, 64), dtype=torch.float32)

    def forward(
        self,
        stage1_outputs: Dict,
        stage2_outputs: Dict,
        lesion_characteristics: List,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Extract all features.

        Returns:
            vessel_features, lesion_features
        """
        vessel_features = self.extract_vessel_features(stage1_outputs)
        lesion_features = self.extract_lesion_features(
            stage2_outputs, lesion_characteristics
        )
        return vessel_features, lesion_features
