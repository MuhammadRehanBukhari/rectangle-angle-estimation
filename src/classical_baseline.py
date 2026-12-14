"""
Classical (Non-NN) Angle Identification Baselines (NNMHA - Semester Project 12)
===============================================================================

Evaluates two deterministic OpenCV methods on the test split:
1. Image Moments (Greyscale PCA):
       theta = 0.5 * atan2(2 * mu11, mu20 - mu02)
2. Minimum Area Bounding Rectangle (cv2.minAreaRect):
       Otsu binary thresholding + external contour + longest box edge angle.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Callable, Tuple

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def parse_angle_from_filename(filepath: Path) -> float:
    """Extract ground-truth angle in degrees from filenames like rect_00000_angle_+3.704200.png."""
    angle_str = filepath.stem.split("_angle_")[-1]
    return float(angle_str)


def predict_angle_moments(img: np.ndarray) -> float:
    """
    Estimate rectangle orientation (degrees) using 2nd-order central image moments.
    Operates directly on greyscale intensities (preserves sub-pixel edge information).
    """
    m = cv2.moments(img, binaryImage=False)
    mu20 = m["mu20"]
    mu02 = m["mu02"]
    mu11 = m["mu11"]

    theta_rad = 0.5 * np.arctan2(2.0 * mu11, mu20 - mu02)
    return float(np.rad2deg(theta_rad))


def predict_angle_min_area_rect(img: np.ndarray) -> float:
    """
    Estimate rectangle orientation (degrees) using Otsu thresholding + cv2.minAreaRect.
    """
    _, binary = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return 0.0

    largest_contour = max(contours, key=cv2.contourArea)
    rect = cv2.minAreaRect(largest_contour)
    box = cv2.boxPoints(rect)

    e1 = box[1] - box[0]
    e2 = box[2] - box[1]
    long_edge = e1 if np.linalg.norm(e1) >= np.linalg.norm(e2) else e2

    if long_edge[0] < 0:
        long_edge = -long_edge

    theta_rad = np.arctan2(long_edge[1], long_edge[0])
    return float(np.rad2deg(theta_rad))


def evaluate_method(
    image_paths: list[Path],
    predictor: Callable[[np.ndarray], float],
) -> Tuple[np.ndarray, np.ndarray, dict]:
    """Run a predictor over all images and compute MAE, RMSE, and Max Error (degrees)."""
    y_true = []
    y_pred = []

    for path in image_paths:
        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        y_true.append(parse_angle_from_filename(path))
        y_pred.append(predictor(img))

    y_true_arr = np.array(y_true, dtype=np.float64)
    y_pred_arr = np.array(y_pred, dtype=np.float64)
    abs_err = np.abs(y_pred_arr - y_true_arr)

    metrics = {
        "mae_deg": float(np.mean(abs_err)),
        "rmse_deg": float(np.sqrt(np.mean((y_pred_arr - y_true_arr) ** 2))),
        "max_err_deg": float(np.max(abs_err)),
    }
    return y_true_arr, y_pred_arr, metrics


def save_error_plot(
    y_true: np.ndarray,
    preds_moments: np.ndarray,
    preds_rect: np.ndarray,
    save_path: Path,
) -> None:
    """Plot residual angle errors across [-10, +10] degrees for both classical methods."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)

    for ax, preds, title, color in [
        (axes[0], preds_moments, "Image Moments (Greyscale PCA)", "#1E40AF"),
        (axes[1], preds_rect, "cv2.minAreaRect (Binary Contour)", "#EA580C"),
    ]:
        residuals = preds - y_true
        ax.scatter(y_true, residuals, s=14, alpha=0.65, color=color)
        ax.axhline(0.0, color="#111827", linestyle="--", linewidth=1)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("True Angle (deg)")
        ax.grid(True, alpha=0.25)

    axes[0].set_ylabel("Prediction Error: Pred - True (deg)")
    fig.suptitle("Classical OpenCV Baseline Error Distribution (Test Split)", fontsize=13)
    plt.tight_layout()

    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate classical OpenCV baselines.")
    parser.add_argument("--test-dir", type=Path, default=Path("data/raw/test"))
    parser.add_argument(
        "--plot-path",
        type=Path,
        default=Path("results/figures/classical_baseline_errors.png"),
    )
    args = parser.parse_args()

    image_paths = sorted(args.test_dir.glob("*.png"))
    if not image_paths:
        raise FileNotFoundError(
            f"No PNG images found in '{args.test_dir}'. Run src/generate_data.py first."
        )

    print(f"Evaluating classical baselines on {len(image_paths)} test images...\n")

    y_true, preds_moments, m_moments = evaluate_method(
        image_paths, predict_angle_moments
    )
    _, preds_rect, m_rect = evaluate_method(
        image_paths, predict_angle_min_area_rect
    )

    print(f"{'Method':<34} | {'MAE (deg)':>10} | {'RMSE (deg)':>10} | {'Max Err (deg)':>13}")
    print("-" * 77)
    print(
        f"{'Image Moments (Greyscale PCA)':<34} | "
        f"{m_moments['mae_deg']:>10.4f} | {m_moments['rmse_deg']:>10.4f} | {m_moments['max_err_deg']:>13.4f}"
    )
    print(
        f"{'cv2.minAreaRect (Binary Contour)':<34} | "
        f"{m_rect['mae_deg']:>10.4f} | {m_rect['rmse_deg']:>10.4f} | {m_rect['max_err_deg']:>13.4f}"
    )

    save_error_plot(y_true, preds_moments, preds_rect, args.plot_path)
    print(f"\nError plot saved to '{args.plot_path}'.")


if __name__ == "__main__":
    main()
