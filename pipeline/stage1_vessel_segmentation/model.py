"""
Mask R-CNN and YOLACT Models for Vessel Instance Segmentation

Implements two architecture options:
1. Mask R-CNN: Two-stage detector with mask prediction
2. YOLACT: Single-stage real-time instance segmentation
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import RoIAlign, nms, box_iou
from typing import Dict, List, Tuple, Optional
import numpy as np

from .backbone import ResNetFPN


class RPN(nn.Module):
    """Region Proposal Network for generating object proposals"""

    def __init__(
        self,
        in_channels: int,
        num_anchors: int,
        hidden_dim: int = 512,
    ):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, hidden_dim, kernel_size=3, padding=1)
        self.cls_logits = nn.Conv2d(hidden_dim, num_anchors * 2, kernel_size=1)  # fg/bg
        self.bbox_pred = nn.Conv2d(hidden_dim, num_anchors * 4, kernel_size=1)   # dx, dy, dw, dh

        self._init_weights()

    def _init_weights(self):
        for layer in [self.conv, self.cls_logits, self.bbox_pred]:
            nn.init.normal_(layer.weight, std=0.01)
            nn.init.zeros_(layer.bias)

    def forward(self, features: Dict[str, torch.Tensor]) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        """
        Generate proposals for each FPN level.

        Returns:
            cls_logits: List of classification logits per level
            bbox_preds: List of bbox regression predictions per level
        """
        cls_logits = []
        bbox_preds = []

        for level_name, feat in features.items():
            x = F.relu(self.conv(feat))
            cls_logits.append(self.cls_logits(x))
            bbox_preds.append(self.bbox_pred(x))

        return cls_logits, bbox_preds


class AnchorGenerator:
    """Generate anchors for RPN at multiple scales and aspect ratios"""

    def __init__(
        self,
        sizes: Tuple[int, ...] = (32, 64, 128, 256, 512),
        aspect_ratios: Tuple[float, ...] = (0.5, 1.0, 2.0),
        strides: Tuple[int, ...] = (4, 8, 16, 32, 64),
    ):
        self.sizes = sizes
        self.aspect_ratios = aspect_ratios
        self.strides = strides

    def generate(self, feature_maps: Dict[str, torch.Tensor], image_size: Tuple[int, int]) -> List[torch.Tensor]:
        """Generate anchors for all FPN levels"""
        anchors = []
        device = next(iter(feature_maps.values())).device

        for (level_name, feat), size, stride in zip(
            feature_maps.items(), self.sizes, self.strides
        ):
            h, w = feat.shape[-2:]
            level_anchors = self._generate_level_anchors(h, w, size, stride, device)
            anchors.append(level_anchors)

        return anchors

    def _generate_level_anchors(
        self, feat_h: int, feat_w: int, base_size: int, stride: int, device: torch.device
    ) -> torch.Tensor:
        """Generate anchors for a single FPN level"""
        # Create grid of anchor centers
        shifts_x = torch.arange(0, feat_w, device=device) * stride + stride // 2
        shifts_y = torch.arange(0, feat_h, device=device) * stride + stride // 2
        shift_y, shift_x = torch.meshgrid(shifts_y, shifts_x, indexing='ij')
        shifts = torch.stack([shift_x, shift_y, shift_x, shift_y], dim=-1).reshape(-1, 4)

        # Generate base anchors
        base_anchors = []
        for ratio in self.aspect_ratios:
            w = base_size * np.sqrt(ratio)
            h = base_size / np.sqrt(ratio)
            base_anchors.append([-w/2, -h/2, w/2, h/2])
        base_anchors = torch.tensor(base_anchors, device=device)

        # Combine shifts and base anchors
        anchors = shifts.unsqueeze(1) + base_anchors.unsqueeze(0)
        return anchors.reshape(-1, 4)

    @property
    def num_anchors_per_location(self) -> int:
        return len(self.aspect_ratios)


class ROIHead(nn.Module):
    """ROI head for classification, bbox regression, and mask prediction"""

    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        roi_pool_size: int = 7,
        mask_pool_size: int = 14,
        hidden_dim: int = 1024,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.roi_pool_size = roi_pool_size
        self.mask_pool_size = mask_pool_size

        # ROI Align for detection head
        self.roi_align = RoIAlign(
            output_size=roi_pool_size,
            spatial_scale=1.0,  # Will be set per level
            sampling_ratio=2,
        )

        # Detection head (classification + bbox regression)
        self.fc1 = nn.Linear(in_channels * roi_pool_size * roi_pool_size, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.cls_score = nn.Linear(hidden_dim, num_classes)
        self.bbox_pred = nn.Linear(hidden_dim, num_classes * 4)

        # Mask head
        self.mask_roi_align = RoIAlign(
            output_size=mask_pool_size,
            spatial_scale=1.0,
            sampling_ratio=2,
        )
        self.mask_conv1 = nn.Conv2d(in_channels, 256, kernel_size=3, padding=1)
        self.mask_conv2 = nn.Conv2d(256, 256, kernel_size=3, padding=1)
        self.mask_conv3 = nn.Conv2d(256, 256, kernel_size=3, padding=1)
        self.mask_conv4 = nn.Conv2d(256, 256, kernel_size=3, padding=1)
        self.mask_deconv = nn.ConvTranspose2d(256, 256, kernel_size=2, stride=2)
        self.mask_pred = nn.Conv2d(256, num_classes, kernel_size=1)

        self._init_weights()

    def _init_weights(self):
        for m in [self.fc1, self.fc2, self.cls_score, self.bbox_pred]:
            nn.init.xavier_uniform_(m.weight)
            nn.init.zeros_(m.bias)
        for m in [self.mask_conv1, self.mask_conv2, self.mask_conv3, self.mask_conv4]:
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            nn.init.zeros_(m.bias)

    def forward(
        self,
        features: Dict[str, torch.Tensor],
        proposals: torch.Tensor,
        image_shapes: List[Tuple[int, int]],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            features: FPN feature maps
            proposals: ROI proposals (N, 4) in xyxy format
            image_shapes: List of (H, W) for each image

        Returns:
            cls_scores: Classification scores (N, num_classes)
            bbox_preds: Bbox predictions (N, num_classes * 4)
            mask_preds: Mask predictions (N, num_classes, H, W)
        """
        # For simplicity, use P3 features (can be extended to multi-level ROI)
        feat = features.get("P3", features.get("P4"))
        batch_indices = torch.zeros(proposals.shape[0], device=proposals.device)
        rois = torch.cat([batch_indices.unsqueeze(1), proposals], dim=1)

        # ROI pooling for detection
        spatial_scale = 1.0 / 8  # P3 stride
        pooled = RoIAlign(
            output_size=self.roi_pool_size,
            spatial_scale=spatial_scale,
            sampling_ratio=2,
        )(feat, rois)

        # Detection head
        x = pooled.flatten(start_dim=1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        cls_scores = self.cls_score(x)
        bbox_preds = self.bbox_pred(x)

        # Mask head
        mask_pooled = RoIAlign(
            output_size=self.mask_pool_size,
            spatial_scale=spatial_scale,
            sampling_ratio=2,
        )(feat, rois)

        m = F.relu(self.mask_conv1(mask_pooled))
        m = F.relu(self.mask_conv2(m))
        m = F.relu(self.mask_conv3(m))
        m = F.relu(self.mask_conv4(m))
        m = F.relu(self.mask_deconv(m))
        mask_preds = self.mask_pred(m)

        return cls_scores, bbox_preds, mask_preds


class MaskRCNN(nn.Module):
    """
    Mask R-CNN for vessel instance segmentation.

    Architecture:
    1. Backbone (ResNet-FPN) for feature extraction
    2. RPN for region proposals
    3. ROI head for classification, bbox regression, and mask prediction
    """

    def __init__(
        self,
        num_classes: int = 26,
        backbone_name: str = "resnet50",
        pretrained: bool = True,
        fpn_channels: int = 256,
        in_channels: int = 1,
    ):
        super().__init__()
        self.num_classes = num_classes

        # Backbone with FPN
        self.backbone = ResNetFPN(
            backbone_name=backbone_name,
            pretrained=pretrained,
            fpn_channels=fpn_channels,
            in_channels=in_channels,
        )

        # Anchor generator
        self.anchor_generator = AnchorGenerator()

        # Region Proposal Network
        self.rpn = RPN(
            in_channels=fpn_channels,
            num_anchors=self.anchor_generator.num_anchors_per_location,
        )

        # ROI Head
        self.roi_head = ROIHead(
            in_channels=fpn_channels,
            num_classes=num_classes,
        )

    def forward(
        self,
        images: torch.Tensor,
        targets: Optional[List[Dict[str, torch.Tensor]]] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass.

        Args:
            images: Input images (B, C, H, W)
            targets: Optional list of target dicts with 'boxes', 'labels', 'masks'

        Returns:
            During training: Dictionary of losses
            During inference: List of prediction dicts
        """
        # Extract features
        features = self.backbone(images)

        # Generate proposals
        rpn_cls, rpn_bbox = self.rpn(features)

        # Generate anchors
        image_size = images.shape[-2:]
        anchors = self.anchor_generator.generate(features, image_size)

        if self.training and targets is not None:
            # Training mode: compute losses
            return self._compute_losses(
                features, rpn_cls, rpn_bbox, anchors, targets, image_size
            )
        else:
            # Inference mode: generate predictions
            return self._inference(
                features, rpn_cls, rpn_bbox, anchors, image_size
            )

    def _compute_losses(
        self,
        features: Dict[str, torch.Tensor],
        rpn_cls: List[torch.Tensor],
        rpn_bbox: List[torch.Tensor],
        anchors: List[torch.Tensor],
        targets: List[Dict[str, torch.Tensor]],
        image_size: Tuple[int, int],
    ) -> Dict[str, torch.Tensor]:
        """Compute all losses for training"""
        # Simplified loss computation (full implementation would include
        # proper proposal sampling, target assignment, etc.)

        losses = {
            "rpn_cls_loss": torch.tensor(0.0, device=features["P3"].device),
            "rpn_bbox_loss": torch.tensor(0.0, device=features["P3"].device),
            "rcnn_cls_loss": torch.tensor(0.0, device=features["P3"].device),
            "rcnn_bbox_loss": torch.tensor(0.0, device=features["P3"].device),
            "mask_loss": torch.tensor(0.0, device=features["P3"].device),
        }

        # Use GT boxes as proposals for training
        for target in targets:
            gt_boxes = target["boxes"]
            gt_labels = target["labels"]

            if gt_boxes.numel() == 0:
                continue

            # ROI head forward
            cls_scores, bbox_preds, mask_preds = self.roi_head(
                features, gt_boxes, [image_size]
            )

            # Classification loss
            losses["rcnn_cls_loss"] += F.cross_entropy(cls_scores, gt_labels)

            # Mask loss (if masks provided)
            if "masks" in target:
                gt_masks = target["masks"]
                # Simplified mask loss
                for i, label in enumerate(gt_labels):
                    if i < mask_preds.shape[0]:
                        pred_mask = mask_preds[i, label]
                        gt_mask = F.interpolate(
                            gt_masks[i:i+1].unsqueeze(0).float(),
                            size=pred_mask.shape[-2:],
                            mode='bilinear',
                            align_corners=False,
                        ).squeeze()
                        losses["mask_loss"] += F.binary_cross_entropy_with_logits(
                            pred_mask, gt_mask
                        )

        return losses

    def _inference(
        self,
        features: Dict[str, torch.Tensor],
        rpn_cls: List[torch.Tensor],
        rpn_bbox: List[torch.Tensor],
        anchors: List[torch.Tensor],
        image_size: Tuple[int, int],
    ) -> List[Dict[str, torch.Tensor]]:
        """Generate predictions during inference"""
        device = features["P3"].device

        # Generate proposals from RPN (simplified)
        all_proposals = []
        all_scores = []

        for cls_logits, bbox_deltas, level_anchors in zip(rpn_cls, rpn_bbox, anchors):
            # Get objectness scores
            scores = torch.sigmoid(cls_logits[:, :, 1].flatten())  # foreground score

            # Apply bbox deltas (simplified)
            proposals = level_anchors.to(device)

            # Filter by score
            keep = scores > 0.5
            if keep.sum() > 0:
                all_proposals.append(proposals[keep[:proposals.shape[0]]])
                all_scores.append(scores[keep[:proposals.shape[0]]])

        if not all_proposals:
            return [{
                "boxes": torch.zeros((0, 4), device=device),
                "labels": torch.zeros((0,), dtype=torch.long, device=device),
                "scores": torch.zeros((0,), device=device),
                "masks": torch.zeros((0, *image_size), device=device),
            }]

        proposals = torch.cat(all_proposals, dim=0)

        # Clip to image bounds
        proposals[:, 0::2].clamp_(0, image_size[1])
        proposals[:, 1::2].clamp_(0, image_size[0])

        # ROI head forward
        cls_scores, bbox_preds, mask_preds = self.roi_head(
            features, proposals[:100], [image_size]  # Limit proposals
        )

        # Get predictions
        scores, labels = cls_scores.softmax(dim=1).max(dim=1)

        # Filter background and low scores
        keep = (labels > 0) & (scores > 0.5)

        return [{
            "boxes": proposals[:100][keep],
            "labels": labels[keep],
            "scores": scores[keep],
            "masks": mask_preds[keep].sigmoid(),
        }]


class ProtoNet(nn.Module):
    """Prototype generation network for YOLACT"""

    def __init__(self, in_channels: int, num_protos: int = 32):
        super().__init__()
        self.num_protos = num_protos

        self.conv1 = nn.Conv2d(in_channels, 256, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(256, 256, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(256, 256, kernel_size=3, padding=1)
        self.upsample = nn.ConvTranspose2d(256, 256, kernel_size=2, stride=2)
        self.conv4 = nn.Conv2d(256, num_protos, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        x = F.relu(self.upsample(x))
        return self.conv4(x)


class PredictionHead(nn.Module):
    """YOLACT prediction head for class, bbox, and mask coefficients"""

    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        num_anchors: int,
        num_protos: int = 32,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.num_anchors = num_anchors
        self.num_protos = num_protos

        self.conv = nn.Conv2d(in_channels, 256, kernel_size=3, padding=1)
        self.cls_conv = nn.Conv2d(256, num_anchors * num_classes, kernel_size=3, padding=1)
        self.bbox_conv = nn.Conv2d(256, num_anchors * 4, kernel_size=3, padding=1)
        self.mask_conv = nn.Conv2d(256, num_anchors * num_protos, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = F.relu(self.conv(x))
        cls_pred = self.cls_conv(x)
        bbox_pred = self.bbox_conv(x)
        mask_coef = self.mask_conv(x).tanh()  # Coefficients in [-1, 1]
        return cls_pred, bbox_pred, mask_coef


class YOLACT(nn.Module):
    """
    YOLACT: Real-time Instance Segmentation

    Single-stage instance segmentation with prototype-based mask generation.
    Faster than Mask R-CNN but may have slightly lower accuracy.
    """

    def __init__(
        self,
        num_classes: int = 26,
        backbone_name: str = "resnet50",
        pretrained: bool = True,
        fpn_channels: int = 256,
        in_channels: int = 1,
        num_protos: int = 32,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.num_protos = num_protos

        # Backbone with FPN
        self.backbone = ResNetFPN(
            backbone_name=backbone_name,
            pretrained=pretrained,
            fpn_channels=fpn_channels,
            in_channels=in_channels,
        )

        # Prototype network (uses P3 features)
        self.protonet = ProtoNet(fpn_channels, num_protos)

        # Anchor generator
        self.anchor_generator = AnchorGenerator()

        # Prediction heads (one shared head for all FPN levels)
        self.prediction_head = PredictionHead(
            in_channels=fpn_channels,
            num_classes=num_classes,
            num_anchors=self.anchor_generator.num_anchors_per_location,
            num_protos=num_protos,
        )

    def forward(
        self,
        images: torch.Tensor,
        targets: Optional[List[Dict[str, torch.Tensor]]] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass.

        Args:
            images: Input images (B, C, H, W)
            targets: Optional list of target dicts

        Returns:
            During training: Dictionary of losses
            During inference: List of prediction dicts
        """
        batch_size = images.shape[0]
        image_size = images.shape[-2:]

        # Extract features
        features = self.backbone(images)

        # Generate prototypes from P3
        protos = self.protonet(features["P3"])
        protos = F.interpolate(protos, size=image_size, mode='bilinear', align_corners=False)

        # Predictions from each FPN level
        all_cls_preds = []
        all_bbox_preds = []
        all_mask_coefs = []

        for level_name in ["P3", "P4", "P5", "P6"]:
            if level_name in features:
                cls_pred, bbox_pred, mask_coef = self.prediction_head(features[level_name])
                all_cls_preds.append(cls_pred)
                all_bbox_preds.append(bbox_pred)
                all_mask_coefs.append(mask_coef)

        if self.training and targets is not None:
            return self._compute_losses(
                all_cls_preds, all_bbox_preds, all_mask_coefs, protos, targets
            )
        else:
            return self._inference(
                all_cls_preds, all_bbox_preds, all_mask_coefs, protos, image_size
            )

    def _compute_losses(
        self,
        cls_preds: List[torch.Tensor],
        bbox_preds: List[torch.Tensor],
        mask_coefs: List[torch.Tensor],
        protos: torch.Tensor,
        targets: List[Dict[str, torch.Tensor]],
    ) -> Dict[str, torch.Tensor]:
        """Compute YOLACT losses"""
        device = protos.device

        losses = {
            "cls_loss": torch.tensor(0.0, device=device),
            "bbox_loss": torch.tensor(0.0, device=device),
            "mask_loss": torch.tensor(0.0, device=device),
        }

        # Simplified loss computation
        # Full implementation would include proper anchor matching

        return losses

    def _inference(
        self,
        cls_preds: List[torch.Tensor],
        bbox_preds: List[torch.Tensor],
        mask_coefs: List[torch.Tensor],
        protos: torch.Tensor,
        image_size: Tuple[int, int],
    ) -> List[Dict[str, torch.Tensor]]:
        """Generate predictions during inference"""
        device = protos.device
        batch_size = protos.shape[0]

        results = []
        for b in range(batch_size):
            # Gather predictions from all levels
            all_scores = []
            all_labels = []
            all_coefs = []

            for cls_pred, mask_coef in zip(cls_preds, mask_coefs):
                # Reshape predictions
                B, C, H, W = cls_pred.shape
                num_anchors = C // self.num_classes

                cls_scores = cls_pred[b].view(num_anchors, self.num_classes, H, W)
                cls_scores = cls_scores.permute(0, 2, 3, 1).reshape(-1, self.num_classes)
                scores, labels = cls_scores.softmax(dim=1).max(dim=1)

                coefs = mask_coef[b].view(num_anchors, self.num_protos, H, W)
                coefs = coefs.permute(0, 2, 3, 1).reshape(-1, self.num_protos)

                # Filter by confidence
                keep = (labels > 0) & (scores > 0.5)
                all_scores.append(scores[keep])
                all_labels.append(labels[keep])
                all_coefs.append(coefs[keep])

            if all_scores:
                scores = torch.cat(all_scores)
                labels = torch.cat(all_labels)
                coefs = torch.cat(all_coefs)

                # Generate masks from prototypes and coefficients
                # masks = (coefs @ protos[b].view(self.num_protos, -1)).view(-1, *image_size)
                masks = torch.matmul(coefs, protos[b].view(self.num_protos, -1))
                masks = masks.view(-1, *image_size).sigmoid()

                results.append({
                    "boxes": torch.zeros((scores.shape[0], 4), device=device),  # Would need anchor decoding
                    "labels": labels,
                    "scores": scores,
                    "masks": masks,
                })
            else:
                results.append({
                    "boxes": torch.zeros((0, 4), device=device),
                    "labels": torch.zeros((0,), dtype=torch.long, device=device),
                    "scores": torch.zeros((0,), device=device),
                    "masks": torch.zeros((0, *image_size), device=device),
                })

        return results
