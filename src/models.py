"""
ResNet-Based CNN + MLP Architecture (NNMHA - Semester Project 12)
=================================================================

Inspired by He et al., "Deep Residual Learning for Image Recognition" (2016).

Residual Block Equation:
    y = ReLU( F(x, {W_i}) + shortcut(x) )

Key Design Choices for Authentic End-to-End Sub-Degree Angle Estimation:
1. Strided Stem (stride=2): Preserves fine anti-aliased sub-pixel
   edge gradients on the full 128x128 input without hard-coded cropping.
2. Compact Residual Backbone (~192k-193k params): Strided 3x3 convolutions
   (16 -> 24 -> 48 -> 64 -> 64) avoid aggressive max-pooling and reduce
   overfitting compared to over-parameterized backbones.
3. Dual Global Pooling (AvgPool + MaxPool): Strictly translation-invariant
   across the full canvas while capturing both average edge orientation
   statistics and peak boundary responses.
4. Swappable MLP Head: Identical backbone for classification (K logits) and
   regression (1 scalar output).
"""

from __future__ import annotations

from typing import Literal

import torch
import torch.nn as nn


class ResidualBlock(nn.Module):
    """Standard 2-layer residual block with optional 1x1 projection shortcut."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

        self.conv2 = nn.Conv2d(
            out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels)

        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = out + self.shortcut(x)
        return self.relu(out)


class RectangleAngleNet(nn.Module):
    """Compact ResNet CNN backbone + Dual Global Pooling + MLP head."""

    def __init__(
        self,
        mode: Literal["classification", "regression"] = "classification",
        num_classes: int = 20,
    ) -> None:
        super().__init__()
        if mode not in ("classification", "regression"):
            raise ValueError(f"Unsupported mode '{mode}'. Expected 'classification' or 'regression'.")
        self.mode = mode
        self.num_classes = num_classes

        # Stem: (1, 128, 128) -> (16, 64, 64) via strided 3x3 conv (preserves edge gradients, 4x faster)
        self.stem = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
        )

        # Compact hardware-friendly residual stages (~192k-193k params total)
        self.stage1 = ResidualBlock(16, 24, stride=2)  # -> (24, 32, 32)
        self.stage2 = ResidualBlock(24, 48, stride=2)  # -> (48, 16, 16)
        self.stage3 = ResidualBlock(48, 64, stride=2)  # -> (64, 8, 8)
        self.stage4 = ResidualBlock(64, 64, stride=1)  # -> (64, 8, 8)

        # Dual Global Pooling: AvgPool + MaxPool -> 128 translation-invariant features
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.gmp = nn.AdaptiveMaxPool2d((1, 1))

        # Swappable MLP head
        out_dim = num_classes if mode == "classification" else 1
        self.mlp_head = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)

        feat_avg = self.gap(x).flatten(1)
        feat_max = self.gmp(x).flatten(1)
        feat = torch.cat([feat_avg, feat_max], dim=1)

        out = self.mlp_head(feat)
        if self.mode == "regression":
            return out.squeeze(-1)
        return out


def count_parameters(model: nn.Module) -> int:
    """Return total number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
