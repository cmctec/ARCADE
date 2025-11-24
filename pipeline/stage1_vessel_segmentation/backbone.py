"""
Feature Pyramid Network (FPN) Backbone for Vessel Segmentation

Supports ResNet-50 and ResNet-101 backbones with FPN for multi-scale feature extraction.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet50, resnet101, ResNet50_Weights, ResNet101_Weights
from typing import Dict, List, Tuple, Optional


class FPNBlock(nn.Module):
    """Feature Pyramid Network lateral connection and top-down pathway"""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.lateral = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        self.smooth = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor, top_down: Optional[torch.Tensor] = None) -> torch.Tensor:
        lateral = self.lateral(x)
        if top_down is not None:
            # Upsample top-down feature to match lateral size
            top_down = F.interpolate(top_down, size=lateral.shape[-2:], mode='nearest')
            lateral = lateral + top_down
        return self.smooth(lateral)


class ResNetFPN(nn.Module):
    """
    ResNet backbone with Feature Pyramid Network for multi-scale feature extraction.

    Outputs feature maps at 5 scales (P2-P6) suitable for RPN and ROI operations.
    """

    def __init__(
        self,
        backbone_name: str = "resnet50",
        pretrained: bool = True,
        fpn_channels: int = 256,
        in_channels: int = 1,  # Grayscale input
    ):
        super().__init__()
        self.fpn_channels = fpn_channels

        # Load pretrained backbone
        if backbone_name == "resnet50":
            weights = ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
            backbone = resnet50(weights=weights)
            self.layer_channels = [256, 512, 1024, 2048]
        elif backbone_name == "resnet101":
            weights = ResNet101_Weights.IMAGENET1K_V2 if pretrained else None
            backbone = resnet101(weights=weights)
            self.layer_channels = [256, 512, 1024, 2048]
        else:
            raise ValueError(f"Unsupported backbone: {backbone_name}")

        # Modify first conv for grayscale input
        self.conv1 = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
        if pretrained and in_channels == 1:
            # Average RGB weights for grayscale
            with torch.no_grad():
                self.conv1.weight.copy_(backbone.conv1.weight.mean(dim=1, keepdim=True))

        self.bn1 = backbone.bn1
        self.relu = backbone.relu
        self.maxpool = backbone.maxpool

        # ResNet stages (C2-C5)
        self.layer1 = backbone.layer1  # C2: stride 4
        self.layer2 = backbone.layer2  # C3: stride 8
        self.layer3 = backbone.layer3  # C4: stride 16
        self.layer4 = backbone.layer4  # C5: stride 32

        # FPN lateral connections (C2-C5 -> P2-P5)
        self.fpn_c5 = FPNBlock(self.layer_channels[3], fpn_channels)
        self.fpn_c4 = FPNBlock(self.layer_channels[2], fpn_channels)
        self.fpn_c3 = FPNBlock(self.layer_channels[1], fpn_channels)
        self.fpn_c2 = FPNBlock(self.layer_channels[0], fpn_channels)

        # P6 is obtained via stride-2 conv on P5
        self.p6_conv = nn.Conv2d(fpn_channels, fpn_channels, kernel_size=3, stride=2, padding=1)

        self._init_fpn_weights()

    def _init_fpn_weights(self):
        """Initialize FPN layers with Xavier initialization"""
        for m in [self.fpn_c5, self.fpn_c4, self.fpn_c3, self.fpn_c2, self.p6_conv]:
            if isinstance(m, FPNBlock):
                nn.init.xavier_uniform_(m.lateral.weight)
                nn.init.xavier_uniform_(m.smooth.weight)
                nn.init.zeros_(m.lateral.bias)
                nn.init.zeros_(m.smooth.bias)
            elif isinstance(m, nn.Conv2d):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Forward pass through backbone and FPN.

        Args:
            x: Input tensor of shape (B, C, H, W)

        Returns:
            Dictionary of feature maps {P2, P3, P4, P5, P6}
        """
        # Bottom-up pathway (ResNet)
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        c2 = self.layer1(x)   # stride 4
        c3 = self.layer2(c2)  # stride 8
        c4 = self.layer3(c3)  # stride 16
        c5 = self.layer4(c4)  # stride 32

        # Top-down pathway with lateral connections
        p5 = self.fpn_c5(c5)
        p4 = self.fpn_c4(c4, p5)
        p3 = self.fpn_c3(c3, p4)
        p2 = self.fpn_c2(c2, p3)

        # P6 for larger anchors
        p6 = self.p6_conv(p5)

        return {
            "P2": p2,  # stride 4,  largest feature map
            "P3": p3,  # stride 8
            "P4": p4,  # stride 16
            "P5": p5,  # stride 32
            "P6": p6,  # stride 64, smallest feature map
        }

    def get_output_channels(self) -> int:
        """Return the number of output channels for each FPN level"""
        return self.fpn_channels


class EfficientNetFPN(nn.Module):
    """
    EfficientNet backbone with FPN (alternative backbone option).
    """

    def __init__(
        self,
        model_name: str = "efficientnet_b4",
        pretrained: bool = True,
        fpn_channels: int = 256,
        in_channels: int = 1,
    ):
        super().__init__()
        from torchvision.models import efficientnet_b4, EfficientNet_B4_Weights

        self.fpn_channels = fpn_channels

        weights = EfficientNet_B4_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = efficientnet_b4(weights=weights)

        # Modify first conv for grayscale
        self.features = backbone.features
        original_conv = self.features[0][0]
        self.features[0][0] = nn.Conv2d(
            in_channels, original_conv.out_channels,
            kernel_size=original_conv.kernel_size,
            stride=original_conv.stride,
            padding=original_conv.padding,
            bias=False
        )

        if pretrained and in_channels == 1:
            with torch.no_grad():
                self.features[0][0].weight.copy_(
                    original_conv.weight.mean(dim=1, keepdim=True)
                )

        # EfficientNet-B4 layer channels at different stages
        self.layer_channels = [24, 32, 56, 160, 448]  # After stages 1-5

        # FPN blocks
        self.fpn_blocks = nn.ModuleList([
            FPNBlock(ch, fpn_channels) for ch in reversed(self.layer_channels)
        ])

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Extract multi-scale features with FPN"""
        features = []
        for i, block in enumerate(self.features):
            x = block(x)
            if i in [1, 2, 3, 5, 8]:  # Feature extraction points
                features.append(x)

        # Build FPN
        fpn_features = {}
        prev = None
        for i, (feat, fpn_block) in enumerate(zip(reversed(features), self.fpn_blocks)):
            prev = fpn_block(feat, prev)
            fpn_features[f"P{5-i}"] = prev

        return fpn_features

    def get_output_channels(self) -> int:
        return self.fpn_channels
