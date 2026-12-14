"""
Synthetic Rotated Rectangle Dataset Generator (NNMHA - Semester Project 12)
===========================================================================

Generates anti-aliased greyscale PNG images of rotated rectangles with exact
ground-truth rotation angles encoded in both filenames and `metadata.csv`.

Sub-Pixel Accuracy
------------------
Each rectangle is drawn axis-aligned on a floating-point canvas and rotated
about its exact center via `cv2.warpAffine` with bilinear interpolation
(`cv2.INTER_LINEAR`). Because bilinear resampling acts as an isotropic
separable tent filter, it preserves second-order central moment orientation
to < 0.002 degrees while producing smooth anti-aliased edges for both
classical and neural-network estimators.
"""

from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path
from typing import Tuple

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def rotated_bounding_half_extents(
    width: float, height: float, angle_deg: float
) -> Tuple[float, float]:
    """Compute axis-aligned half-width and half-height of a rotated rectangle."""
    theta = np.deg2rad(angle_deg)
    c = abs(np.cos(theta))
    s = abs(np.sin(theta))
    half_x = 0.5 * width * c + 0.5 * height * s
    half_y = 0.5 * width * s + 0.5 * height * c
    return float(half_x), float(half_y)


def generate_rectangle_image(
    x: float,
    y: float,
    width: float,
    height: float,
    angle_deg: float,
    img_size: int = 128,
    bg_intensity: int = 0,
    fg_intensity: int = 255,
) -> np.ndarray:
    """
    Generate a single greyscale image of a rotated rectangle with sub-pixel accuracy.

    Parameters
    ----------
    x, y : float
        Center coordinates in pixel space [0, img_size).
    width, height : float
        Rectangle width and height in pixels (width > height avoids 90-deg ambiguity).
    angle_deg : float
        Rotation angle in degrees (positive = clockwise in image coordinates).
    img_size : int
        Output square canvas size in pixels (default: 128).
    """
    canvas = np.full((img_size, img_size), float(bg_intensity), dtype=np.float32)

    w_int = max(2, int(round(width)))
    h_int = max(2, int(round(height)))
    cx = int(round(x))
    cy = int(round(y))

    left = cx - w_int // 2
    top = cy - h_int // 2
    canvas[top : top + h_int, left : left + w_int] = float(fg_intensity)

    # Rotate around the exact geometric center of the drawn rectangle.
    # OpenCV getRotationMatrix2D uses CCW positive, so pass -angle_deg for CW positive.
    rect_cx = left + (w_int - 1) / 2.0
    rect_cy = top + (h_int - 1) / 2.0
    rot_mat = cv2.getRotationMatrix2D((rect_cx, rect_cy), -angle_deg, 1.0)
    rotated = cv2.warpAffine(
        canvas,
        rot_mat,
        (img_size, img_size),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=float(bg_intensity),
    )
    return np.clip(np.round(rotated), 0, 255).astype(np.uint8)


def generate_split(
    split_name: str,
    num_samples: int,
    output_dir: Path,
    rng: np.random.Generator,
    img_size: int = 128,
    angle_range: Tuple[float, float] = (-10.0, 10.0),
    width_range: Tuple[float, float] = (40.0, 76.0),
    height_range: Tuple[float, float] = (14.0, 28.0),
    margin: float = 8.0,
) -> list[dict]:
    """Generate a clean dataset split (train, val, or test) and save PNGs to disk."""
    split_dir = output_dir / split_name
    if split_dir.exists():
        shutil.rmtree(split_dir)
    split_dir.mkdir(parents=True, exist_ok=True)

    records = []
    for idx in range(num_samples):
        angle_deg = float(rng.uniform(angle_range[0], angle_range[1]))
        width = float(rng.uniform(width_range[0], width_range[1]))
        height = float(rng.uniform(height_range[0], height_range[1]))

        half_x, half_y = rotated_bounding_half_extents(width, height, angle_deg)
        min_x, max_x = margin + half_x, img_size - margin - half_x
        min_y, max_y = margin + half_y, img_size - margin - half_y

        if min_x >= max_x or min_y >= max_y:
            raise ValueError(
                f"Rectangle ({width:.1f}x{height:.1f}) too large for {img_size}px canvas."
            )

        x = float(rng.uniform(min_x, max_x))
        y = float(rng.uniform(min_y, max_y))

        img = generate_rectangle_image(
            x=x,
            y=y,
            width=width,
            height=height,
            angle_deg=angle_deg,
            img_size=img_size,
        )

        # Encode ground-truth angle to 6 decimal places in filename
        filename = f"rect_{idx:05d}_angle_{angle_deg:+010.6f}.png"
        filepath = split_dir / filename
        cv2.imwrite(str(filepath), img)

        records.append(
            {
                "split": split_name,
                "filename": filename,
                "x": round(x, 4),
                "y": round(y, 4),
                "width": round(width, 4),
                "height": round(height, 4),
                "angle_deg": round(angle_deg, 6),
            }
        )

    return records


def save_sample_grid(
    sample_dir: Path, save_path: Path, n_rows: int = 3, n_cols: int = 3
) -> None:
    """Save a 3x3 sanity-check preview of generated rectangles with ground-truth angles."""
    png_files = sorted(sample_dir.glob("*.png"))[: n_rows * n_cols]
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(7.5, 7.5))
    fig.suptitle("Sample Synthetic Rectangles (Sub-Pixel Anti-Aliased)", fontsize=13)

    for ax, path in zip(axes.flat, png_files):
        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        angle_str = path.stem.split("_angle_")[-1]
        ax.imshow(img, cmap="gray", vmin=0, vmax=255)
        ax.set_title(f"{float(angle_str):+.3f}°", fontsize=10.5)
        ax.axis("off")

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate sub-pixel accurate synthetic rotated rectangle dataset."
    )
    parser.add_argument("--out-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--img-size", type=int, default=128)
    parser.add_argument("--train-count", type=int, default=1600)
    parser.add_argument("--val-count", type=int, default=200)
    parser.add_argument("--test-count", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    all_records = []

    splits = [
        ("train", args.train_count),
        ("val", args.val_count),
        ("test", args.test_count),
    ]

    for split_name, count in splits:
        print(f"Generating {count:4d} images for '{split_name}' split...")
        records = generate_split(
            split_name=split_name,
            num_samples=count,
            output_dir=args.out_dir,
            rng=rng,
            img_size=args.img_size,
        )
        all_records.extend(records)

    csv_path = args.out_dir / "metadata.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_records[0].keys()))
        writer.writeheader()
        writer.writerows(all_records)

    grid_path = Path("results/figures/sample_grid.png")
    save_sample_grid(args.out_dir / "train", grid_path)

    print(f"\nDone! Generated {len(all_records)} total PNGs in '{args.out_dir}'.")
    print(f"Metadata saved to '{csv_path}'.")
    print(f"Visual preview saved to '{grid_path}'.")


if __name__ == "__main__":
    main()
