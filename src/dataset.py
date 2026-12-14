"""
PyTorch Dataset, Exact Augmentations, and Corruption Utilities (NNMHA - Project 12)
===================================================================================

Loads greyscale PNG images into memory for fast, reproducible training and provides:
1. Exact, label-preserving geometric augmentations (zero interpolation blur):
   - 180-degree rotation (angle unchanged: theta -> theta)
   - Horizontal flip (angle negated: theta -> -theta)
   - Small integer pixel shift within the safe canvas margin (theta -> theta)
2. Realistic sensor corruptions (for robust training & held-out stress testing):
   - Gaussian noise, Gaussian blur, combined noise+blur, and low contrast.
3. Angle binning and Gaussian soft-target utilities for continuous-aware classification.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Literal, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset


def parse_angle_from_filename(filepath: Path) -> float:
    """Extract ground-truth angle (degrees) from 'rect_00000_angle_+3.704200.png'."""
    return float(filepath.stem.split("_angle_")[-1])


def angle_to_bin(
    angle_deg: float,
    num_classes: int = 20,
    angle_min: float = -10.0,
    angle_max: float = 10.0,
) -> int:
    """Map a continuous angle in [angle_min, angle_max] to a discrete bin index."""
    bin_width = (angle_max - angle_min) / num_classes
    idx = int(np.floor((angle_deg - angle_min) / bin_width))
    return int(np.clip(idx, 0, num_classes - 1))


def bin_to_angle_center(
    bin_idx: int | np.ndarray,
    num_classes: int = 20,
    angle_min: float = -10.0,
    angle_max: float = 10.0,
) -> float | np.ndarray:
    """Convert a discrete bin index (or array) back to its bin-center angle (degrees)."""
    bin_width = (angle_max - angle_min) / num_classes
    return angle_min + (bin_idx + 0.5) * bin_width


def make_gaussian_bin_targets(
    angles: torch.Tensor,
    num_classes: int = 20,
    angle_min: float = -10.0,
    angle_max: float = 10.0,
    sigma: float = 0.4,
) -> torch.Tensor:
    """
    Integrate a Gaussian N(theta, sigma^2) over each bin interval and normalize.
    Provides smooth, ordinal-aware probability targets for classification.
    """
    edges = torch.linspace(
        angle_min, angle_max, num_classes + 1, device=angles.device, dtype=angles.dtype
    )
    cdf = 0.5 * (1.0 + torch.erf((edges[None, :] - angles[:, None]) / (sigma * math.sqrt(2.0))))
    probs = (cdf[:, 1:] - cdf[:, :-1]).clamp_min(1e-8)
    return probs / probs.sum(dim=-1, keepdim=True)


def apply_test_corruption(
    img_uint8: np.ndarray,
    condition: Literal["clean", "noise", "blur", "noise_blur", "low_contrast"],
    rng: np.random.Generator,
) -> np.ndarray:
    """Apply a deterministic test-time sensor corruption to a uint8 greyscale image."""
    valid_conditions = ("clean", "noise", "blur", "noise_blur", "low_contrast")
    if condition not in valid_conditions:
        raise ValueError(
            f"Unsupported corruption condition '{condition}'. Expected one of {valid_conditions}."
        )

    img = img_uint8.astype(np.float32) / 255.0

    if condition == "clean":
        return img_uint8.copy()

    if condition in ("blur", "noise_blur"):
        img = cv2.GaussianBlur(img, ksize=(5, 5), sigmaX=1.2, borderType=cv2.BORDER_REFLECT)

    if condition in ("noise", "noise_blur"):
        noise = rng.normal(0.0, 0.08, size=img.shape).astype(np.float32)
        img = np.clip(img + noise, 0.0, 1.0)

    if condition == "low_contrast":
        img = np.clip(0.20 + 0.35 * img, 0.0, 1.0)

    return np.round(img * 255.0).astype(np.uint8)


def _random_integer_shift(img: torch.Tensor, max_shift: int = 4) -> torch.Tensor:
    """Shift a (1, H, W) tensor by random integer pixels (zero-padded, no interpolation)."""
    dx = int(torch.randint(-max_shift, max_shift + 1, (1,)).item())
    dy = int(torch.randint(-max_shift, max_shift + 1, (1,)).item())
    if dx == 0 and dy == 0:
        return img

    _, h, w = img.shape
    out = torch.zeros_like(img)
    src_y0 = max(0, -dy)
    src_y1 = min(h, h - dy)
    dst_y0 = max(0, dy)
    dst_y1 = min(h, h + dy)

    src_x0 = max(0, -dx)
    src_x1 = min(w, w - dx)
    dst_x0 = max(0, dx)
    dst_x1 = min(w, w + dx)

    out[:, dst_y0:dst_y1, dst_x0:dst_x1] = img[:, src_y0:src_y1, src_x0:src_x1]
    return out


def _apply_random_train_corruption(img: torch.Tensor) -> torch.Tensor:
    """Apply random blur, contrast/brightness, and Gaussian noise during robust training."""
    # Keep 30% of samples completely clean so clean-image precision remains sharp
    if torch.rand(1).item() < 0.30:
        return img

    out = img

    # Random Gaussian blur (separable 5x5 kernel)
    if torch.rand(1).item() < 0.50:
        sigma = float(torch.empty(1).uniform_(0.5, 1.5).item())
        axis = torch.arange(-2, 3, dtype=out.dtype, device=out.device)
        k1d = torch.exp(-(axis ** 2) / (2.0 * sigma ** 2))
        k1d = k1d / k1d.sum()
        kernel = (k1d[:, None] * k1d[None, :])[None, None]
        out = F.conv2d(F.pad(out[None], (2, 2, 2, 2), mode="reflect"), kernel)[0]

    # Random contrast & background offset
    if torch.rand(1).item() < 0.50:
        contrast = float(torch.empty(1).uniform_(0.25, 1.0).item())
        bg = float(torch.empty(1).uniform_(0.0, 0.25).item())
        out = (bg + contrast * out).clamp(0.0, 1.0)

    # Random additive Gaussian sensor noise
    if torch.rand(1).item() < 0.65:
        std = float(torch.empty(1).uniform_(0.02, 0.12).item())
        out = (out + torch.randn_like(out) * std).clamp(0.0, 1.0)

    return out


class RectangleAngleDataset(Dataset):
    """In-memory PyTorch Dataset for rotated rectangle angle classification or regression."""

    def __init__(
        self,
        split_dir: Path | str,
        mode: Literal["classification", "regression"] = "classification",
        num_classes: int = 20,
        angle_min: float = -10.0,
        angle_max: float = 10.0,
        augment_geometry: bool = False,
        augment_corruptions: bool = False,
        max_shift: int = 4,
    ) -> None:
        self.split_dir = Path(split_dir)
        self.mode = mode
        self.num_classes = num_classes
        self.angle_min = angle_min
        self.angle_max = angle_max
        self.augment_geometry = augment_geometry
        self.augment_corruptions = augment_corruptions
        self.max_shift = max_shift

        self.image_paths = sorted(self.split_dir.glob("*.png"))
        if not self.image_paths:
            raise FileNotFoundError(f"No PNG images found in '{self.split_dir}'.")

        self.angles: list[float] = []
        self.images: list[torch.Tensor] = []
        for path in self.image_paths:
            img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if img is None:
                raise RuntimeError(f"Failed to read image: '{path}'.")
            self.images.append(torch.from_numpy(img).float().unsqueeze(0) / 255.0)
            self.angles.append(parse_angle_from_filename(path))

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, float]:
        img_tensor = self.images[idx].clone()
        true_angle = self.angles[idx]

        if self.augment_geometry:
            # 1. Exact 180-degree rotation (rectangle is 180-deg symmetric -> angle unchanged)
            if torch.rand(1).item() < 0.5:
                img_tensor = torch.rot90(img_tensor, k=2, dims=(-2, -1))

            # 2. Exact horizontal flip (reflects orientation -> angle negated)
            if torch.rand(1).item() < 0.5:
                img_tensor = torch.flip(img_tensor, dims=(-1,))
                true_angle = -true_angle

            # 3. Exact integer translation within safe margin (angle unchanged)
            if self.max_shift > 0 and torch.rand(1).item() < 0.5:
                img_tensor = _random_integer_shift(img_tensor, max_shift=self.max_shift)

        if self.augment_corruptions:
            img_tensor = _apply_random_train_corruption(img_tensor)

        if self.mode == "classification":
            label = angle_to_bin(
                true_angle, self.num_classes, self.angle_min, self.angle_max
            )
            target = torch.tensor(label, dtype=torch.long)
        elif self.mode == "regression":
            target = torch.tensor(true_angle, dtype=torch.float32)
        else:
            raise ValueError(f"Unsupported mode: {self.mode}")

        return img_tensor, target, float(true_angle)
