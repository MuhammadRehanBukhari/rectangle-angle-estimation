"""
Unified Training Pipeline for Rotated Rectangle Angle Estimation (NNMHA - Project 12)
=====================================================================================

Trains `RectangleAngleNet` in either of two formulations:

1. Discrete Classification (`--mode classification`):
   - Partitions [-10 deg, +10 deg] into K = 20 equal-width bins (1.0 deg width).
   - Trained with Gaussian soft targets (sigma = 0.4 deg) integrated over each bin
     via soft Cross-Entropy, respecting angle continuity across bin boundaries.
   - Monitored on validation via Softmax Expected Value MAE (degrees).

2. Continuous Regression (`--mode regression`):
   - Normalizes target angles to [-1, +1] (`theta / 10.0`) and trains with MSE loss
     (or Smooth L1) for sharp sub-degree gradients down to < 0.05 deg.
   - Decodes predictions via `(10.0 * out).clamp(-10.0, 10.0)`.

Strict Evaluation Discipline:
   - Only `train/` is used for gradient updates.
   - Only `val/` is used for best-checkpoint selection.
   - `test/` is never loaded or touched during training.
"""

from __future__ import annotations

import argparse
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.dataset import (
    RectangleAngleDataset,
    make_gaussian_bin_targets,
)
from src.models import RectangleAngleNet, count_parameters


def select_device() -> torch.device:
    """Select the fastest available PyTorch compute device (MPS -> CUDA -> CPU)."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def set_seed(seed: int) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def logits_to_expected_angle(
    logits: torch.Tensor,
    num_classes: int,
    angle_min: float = -10.0,
    angle_max: float = 10.0,
) -> torch.Tensor:
    """Compute continuous angle expectation E[theta] = sum_k softmax(z)_k * c_k."""
    probs = torch.softmax(logits, dim=-1)
    bin_indices = torch.arange(num_classes, device=logits.device, dtype=logits.dtype)
    bin_width = (angle_max - angle_min) / num_classes
    bin_centers = angle_min + (bin_indices + 0.5) * bin_width
    return torch.sum(probs * bin_centers, dim=-1)


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    mode: str,
    num_classes: int,
    soft_targets: bool = True,
    gaussian_sigma: float = 0.4,
    reg_loss: str = "mse",
    target_scale: float = 10.0,
    optimizer: torch.optim.Optimizer | None = None,
) -> Tuple[float, float]:
    """
    Run one training or validation epoch.

    Returns
    -------
    avg_loss : float
        Mean loss over all samples in the loader.
    mae_deg : float
        Mean Absolute Error in degrees (Softmax Expected Value for classification,
        clamped continuous output for regression).
    """
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    total_loss = 0.0
    total_abs_err = 0.0
    total_samples = 0

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for images, targets, true_angles in loader:
            images = images.to(device)
            targets = targets.to(device)
            true_angles_t = torch.as_tensor(true_angles, dtype=torch.float32, device=device)

            if is_train:
                optimizer.zero_grad(set_to_none=True)

            outputs = model(images)

            if mode == "classification":
                if soft_targets:
                    soft_dist = make_gaussian_bin_targets(
                        true_angles_t,
                        num_classes=num_classes,
                        angle_min=-10.0,
                        angle_max=10.0,
                        sigma=gaussian_sigma,
                    )
                    log_probs = F.log_softmax(outputs, dim=-1)
                    loss = -(soft_dist * log_probs).sum(dim=-1).mean()
                else:
                    loss = F.cross_entropy(outputs, targets)
                pred_angles = logits_to_expected_angle(outputs, num_classes)
            else:
                norm_targets = true_angles_t / target_scale
                if reg_loss == "mse":
                    loss = F.mse_loss(outputs, norm_targets)
                else:
                    loss = F.smooth_l1_loss(outputs, norm_targets, beta=0.05)
                pred_angles = (outputs * target_scale).clamp(-10.0, 10.0)

            if is_train:
                loss.backward()
                optimizer.step()

            batch_size = images.size(0)
            total_loss += loss.item() * batch_size
            total_abs_err += torch.sum(torch.abs(pred_angles - true_angles_t)).item()
            total_samples += batch_size

    return total_loss / total_samples, total_abs_err / total_samples


def save_training_curves(
    history: Dict[str, List[float]],
    title_label: str,
    save_path: Path,
) -> None:
    """Plot and save training/validation loss and MAE (degrees) curves."""
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    axes[0].plot(epochs, history["train_loss"], label="Train Loss", color="#1E40AF", linewidth=1.6)
    axes[0].plot(epochs, history["val_loss"], label="Val Loss", color="#EA580C", linewidth=1.6)
    axes[0].set_title(f"{title_label} — Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.25)

    axes[1].plot(epochs, history["train_mae"], label="Train MAE", color="#1E40AF", linewidth=1.6)
    axes[1].plot(epochs, history["val_mae"], label="Val MAE", color="#EA580C", linewidth=1.6)
    axes[1].set_title(f"{title_label} — Mean Absolute Error (deg)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("MAE (degrees)")
    axes[1].legend()
    axes[1].grid(True, alpha=0.25)

    fig.suptitle(f"Training Progress — RectangleAngleNet ({title_label})", fontsize=13)
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train RectangleAngleNet for classification or regression."
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["classification", "regression"],
        required=True,
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--figures-dir", type=Path, default=Path("results/figures"))
    parser.add_argument("--num-classes", type=int, default=20)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--loss", type=str, choices=["mse", "smooth_l1"], default="mse")
    parser.add_argument("--gaussian-sigma", type=float, default=0.4)
    parser.add_argument("--hard-targets", action="store_true")
    parser.add_argument("--no-geometry-aug", action="store_true")
    parser.add_argument("--augment-corruptions", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ckpt-name", type=str, default=None)
    parser.add_argument("--plot-name", type=str, default=None)
    args = parser.parse_args()

    set_seed(args.seed)
    device = select_device()
    soft_targets = not args.hard_targets
    aug_geom = not args.no_geometry_aug
    target_scale = 10.0

    tag = "robust" if args.augment_corruptions else f"seed{args.seed}"
    default_ckpt = (
        f"classifier_{tag}.pt" if args.mode == "classification" else f"regressor_{tag}.pt"
    )
    ckpt_name = args.ckpt_name or default_ckpt
    plot_name = args.plot_name or f"training_curves_{args.mode}_{tag}.png"

    print(
        f"Device: {device} | Mode: {args.mode} | Seed: {args.seed} | "
        f"Epochs: {args.epochs} | GeomAug: {aug_geom} | CorruptAug: {args.augment_corruptions}"
    )

    train_ds = RectangleAngleDataset(
        args.data_dir / "train",
        mode=args.mode,
        num_classes=args.num_classes,
        augment_geometry=aug_geom,
        augment_corruptions=args.augment_corruptions,
    )
    val_ds = RectangleAngleDataset(
        args.data_dir / "val",
        mode=args.mode,
        num_classes=args.num_classes,
        augment_geometry=False,
        augment_corruptions=False,
    )

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False)

    model = RectangleAngleNet(mode=args.mode, num_classes=args.num_classes).to(device)
    print(f"Model parameters: {count_parameters(model):,}")

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-5
    )

    history: Dict[str, List[float]] = {
        "train_loss": [],
        "val_loss": [],
        "train_mae": [],
        "val_mae": [],
    }
    best_val_mae = float("inf")
    best_epoch = 0
    args.models_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = args.models_dir / ckpt_name

    start_time = time.time()
    print(
        f"\n{'Epoch':>5} | {'Train Loss':>10} | {'Val Loss':>10} | "
        f"{'Train MAE':>10} | {'Val MAE':>10} | {'LR':>9}"
    )
    print("-" * 70)

    for epoch in range(1, args.epochs + 1):
        train_loss, train_mae = run_epoch(
            model=model,
            loader=train_loader,
            device=device,
            mode=args.mode,
            num_classes=args.num_classes,
            soft_targets=soft_targets,
            gaussian_sigma=args.gaussian_sigma,
            reg_loss=args.loss,
            target_scale=target_scale,
            optimizer=optimizer,
        )
        val_loss, val_mae = run_epoch(
            model=model,
            loader=val_loader,
            device=device,
            mode=args.mode,
            num_classes=args.num_classes,
            soft_targets=soft_targets,
            gaussian_sigma=args.gaussian_sigma,
            reg_loss=args.loss,
            target_scale=target_scale,
            optimizer=None,
        )
        current_lr = optimizer.param_groups[0]["lr"]
        scheduler.step()

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_mae"].append(train_mae)
        history["val_mae"].append(val_mae)

        marker = ""
        if val_mae < best_val_mae:
            best_val_mae = val_mae
            best_epoch = epoch
            marker = " *"
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "mode": args.mode,
                    "num_classes": args.num_classes,
                    "angle_min": -10.0,
                    "angle_max": 10.0,
                    "target_scale": target_scale,
                    "soft_targets": soft_targets,
                    "gaussian_sigma": args.gaussian_sigma,
                    "augment_geometry": aug_geom,
                    "augment_corruptions": args.augment_corruptions,
                    "seed": args.seed,
                    "epoch": epoch,
                    "val_loss": val_loss,
                    "val_mae_deg": val_mae,
                    "history": history,
                },
                ckpt_path,
            )

        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            print(
                f"{epoch:5d} | {train_loss:10.5f} | {val_loss:10.5f} | "
                f"{train_mae:9.4f}° | {val_mae:9.4f}° | {current_lr:9.2e}{marker}",
                flush=True,
            )

    elapsed = time.time() - start_time
    # Update saved checkpoint with total training time
    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        ckpt["train_time_sec"] = round(elapsed, 2)
        torch.save(ckpt, ckpt_path)

    curve_path = args.figures_dir / plot_name
    save_training_curves(history, f"{args.mode} ({tag})", curve_path)

    print(f"\nTraining complete in {elapsed:.1f}s.")
    print(f"Best checkpoint (epoch {best_epoch}, val MAE {best_val_mae:.4f}°) -> '{ckpt_path}'.")
    print(f"Training curves saved to '{curve_path}'.")


if __name__ == "__main__":
    main()
