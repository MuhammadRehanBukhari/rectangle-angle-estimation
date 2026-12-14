"""
Comprehensive Evaluation, Multi-Seed Stability & Robustness Suite (NNMHA - Project 12)
======================================================================================

Evaluates all classical and neural-network methods on the strictly held-out test split:

1. Clean Test Benchmark (`results/tables/evaluation_summary.csv`):
   - Classical: Image Moments (PCA) and cv2.minAreaRect
   - Clean-trained NN Classifier (Argmax & Softmax Expected) and NN Regressor
   - Robust-trained NN Classifier (Argmax & Softmax Expected) and NN Regressor
   - Reports MAE, RMSE, Max Error, Within 0.1 deg (%), Within 0.5 deg (%), Params, ms/img.

2. Multi-Seed Stability (`results/tables/multi_seed_summary.csv`):
   - Aggregates clean-trained models across seeds {42, 123, 7} (mean +/- std).

3. Robustness Stress Test (`results/tables/robustness_summary.csv`):
   - Evaluates classical vs. clean NN vs. robust NN under:
     Clean, Gaussian Noise, Gaussian Blur, Noise + Blur, and Low Contrast.

4. Figures (`results/figures/`):
   - comparison_pred_vs_true.png
   - comparison_residuals.png
   - comparison_error_summary.png
   - worst_case_failures.png
   - robustness_comparison.png
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.classical_baseline import (
    parse_angle_from_filename,
    predict_angle_min_area_rect,
    predict_angle_moments,
)
from src.dataset import apply_test_corruption, bin_to_angle_center
from src.models import RectangleAngleNet, count_parameters
from src.train import logits_to_expected_angle, select_device


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute MAE, RMSE, Max Error, and precision-threshold rates."""
    err = y_pred - y_true
    abs_err = np.abs(err)
    return {
        "mae_deg": float(np.mean(abs_err)),
        "rmse_deg": float(np.sqrt(np.mean(err ** 2))),
        "max_err_deg": float(np.max(abs_err)),
        "within_0_1_pct": float(np.mean(abs_err <= 0.1) * 100.0),
        "within_0_5_pct": float(np.mean(abs_err <= 0.5) * 100.0),
    }


def load_test_images(test_dir: Path) -> Tuple[List[Path], List[np.ndarray], np.ndarray]:
    """Load all test images (uint8) and ground-truth angles once."""
    paths = sorted(test_dir.glob("*.png"))
    if not paths:
        raise FileNotFoundError(f"No PNG images found in '{test_dir}'.")
    imgs = []
    for p in paths:
        img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise RuntimeError(f"Failed to read image: '{p}'.")
        imgs.append(img)
    y_true = np.array([parse_angle_from_filename(p) for p in paths], dtype=np.float64)
    return paths, imgs, y_true


def predict_classical_batch(
    images: List[np.ndarray], predictor
) -> Tuple[np.ndarray, float]:
    """Run a classical OpenCV predictor over uint8 images and measure ms/image."""
    t0 = time.perf_counter()
    preds = np.array([predictor(img) for img in images], dtype=np.float64)
    ms_per_img = (time.perf_counter() - t0) * 1000.0 / len(images)
    return preds, ms_per_img


def load_nn_model(ckpt_path: Path, device: torch.device) -> Tuple[RectangleAngleNet, dict]:
    """Load a saved RectangleAngleNet checkpoint."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    mode = ckpt["mode"]
    num_classes = int(ckpt.get("num_classes", 20))
    model = RectangleAngleNet(mode=mode, num_classes=num_classes).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt


def predict_nn_batch(
    model: RectangleAngleNet,
    ckpt: dict,
    images: List[np.ndarray],
    device: torch.device,
    batch_size: int = 64,
) -> Tuple[Dict[str, np.ndarray], float]:
    """Run a neural network over uint8 images and measure ms/image."""
    tensors = torch.stack(
        [torch.from_numpy(img).float().unsqueeze(0) / 255.0 for img in images]
    )
    mode = ckpt["mode"]
    num_classes = int(ckpt.get("num_classes", 20))
    angle_min = float(ckpt.get("angle_min", -10.0))
    angle_max = float(ckpt.get("angle_max", 10.0))
    target_scale = float(ckpt.get("target_scale", 10.0))

    t0 = time.perf_counter()
    outputs_all = []
    with torch.inference_mode():
        for i in range(0, len(tensors), batch_size):
            batch = tensors[i : i + batch_size].to(device)
            outputs_all.append(model(batch).cpu())
    out = torch.cat(outputs_all, dim=0)
    ms_per_img = (time.perf_counter() - t0) * 1000.0 / len(images)

    if mode == "classification":
        pred_bins = torch.argmax(out, dim=-1).numpy()
        preds_argmax = np.asarray(
            bin_to_angle_center(pred_bins, num_classes, angle_min, angle_max),
            dtype=np.float64,
        )
        preds_exp = (
            logits_to_expected_angle(out, num_classes, angle_min, angle_max)
            .numpy()
            .astype(np.float64)
        )
        return {"argmax": preds_argmax, "expected": preds_exp}, ms_per_img

    preds_reg = (out * target_scale).clamp(angle_min, angle_max).numpy().astype(np.float64)
    return {"reg": preds_reg}, ms_per_img


def plot_pred_vs_true(
    y_true: np.ndarray, results: Dict[str, np.ndarray], save_path: Path
) -> None:
    """Save Predicted vs. True scatter plots across main methods."""
    n = len(results)
    fig, axes = plt.subplots(1, n, figsize=(3.8 * n, 3.9), sharex=True, sharey=True)
    if n == 1:
        axes = [axes]

    colors = ["#1E40AF", "#EA580C", "#7C3AED", "#0D9488", "#DC2626", "#059669", "#2563EB"]
    for ax, (name, y_pred), color in zip(axes, results.items(), colors):
        m = compute_metrics(y_true, y_pred)
        ax.scatter(y_true, y_pred, s=14, alpha=0.65, color=color)
        ax.plot([-10, 10], [-10, 10], "k--", linewidth=1.0)
        ax.set_title(f"{name}\nMAE={m['mae_deg']:.3f}°", fontsize=9.5)
        ax.set_xlabel("True Angle (deg)")
        ax.grid(True, alpha=0.25)

    axes[0].set_ylabel("Predicted Angle (deg)")
    fig.suptitle(f"Predicted vs. True Angles on Held-Out Test Split (N = {len(y_true)})", fontsize=12.5)
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_residuals(
    y_true: np.ndarray, results: Dict[str, np.ndarray], save_path: Path
) -> None:
    """Save residual error (Pred - True) scatter plots."""
    n = len(results)
    fig, axes = plt.subplots(1, n, figsize=(3.8 * n, 3.9), sharex=True, sharey=True)
    if n == 1:
        axes = [axes]

    colors = ["#1E40AF", "#EA580C", "#7C3AED", "#0D9488", "#DC2626", "#059669", "#2563EB"]
    for ax, (name, y_pred), color in zip(axes, results.items(), colors):
        residuals = y_pred - y_true
        ax.scatter(y_true, residuals, s=14, alpha=0.65, color=color)
        ax.axhline(0.0, color="#111827", linestyle="--", linewidth=1.0)
        ax.set_title(name, fontsize=9.5)
        ax.set_xlabel("True Angle (deg)")
        ax.grid(True, alpha=0.25)

    axes[0].set_ylabel("Residual: Pred - True (deg)")
    fig.suptitle("Residual Error Distribution Across Methods (Clean Test Split)", fontsize=12.5)
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_error_summary(
    y_true: np.ndarray, results: Dict[str, np.ndarray], save_path: Path
) -> None:
    """Save grouped MAE/RMSE bar chart and absolute error histograms."""
    names = list(results.keys())
    maes = [compute_metrics(y_true, results[k])["mae_deg"] for k in names]
    rmses = [compute_metrics(y_true, results[k])["rmse_deg"] for k in names]

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.6))

    x = np.arange(len(names))
    w = 0.36
    bars1 = axes[0].bar(x - w / 2, maes, width=w, label="MAE (deg)", color="#1E40AF")
    bars2 = axes[0].bar(x + w / 2, rmses, width=w, label="RMSE (deg)", color="#EA580C")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names, rotation=20, ha="right", fontsize=8.5)
    axes[0].set_ylabel("Error (degrees)")
    axes[0].set_title("Clean Test Error Comparison (Lower is Better)")
    axes[0].legend()
    axes[0].grid(True, axis="y", alpha=0.25)
    for bar in list(bars1) + list(bars2):
        h = bar.get_height()
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            h + 0.005,
            f"{h:.3f}",
            ha="center",
            va="bottom",
            fontsize=7.5,
        )

    colors = ["#1E40AF", "#EA580C", "#7C3AED", "#0D9488", "#DC2626", "#059669", "#2563EB"]
    for (name, y_pred), color in zip(results.items(), colors):
        abs_err = np.abs(y_pred - y_true)
        axes[1].hist(
            abs_err,
            bins=25,
            range=(0.0, 0.8),
            alpha=0.40,
            label=name,
            color=color,
        )
    axes[1].set_xlabel("Absolute Error |Pred - True| (deg)")
    axes[1].set_ylabel("Number of Test Images")
    axes[1].set_title("Absolute Error Distribution (Clean Test Split)")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.25)

    fig.suptitle("Quantitative Benchmark Summary — Classical vs. Neural Networks", fontsize=13)
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_worst_cases(
    images: List[np.ndarray],
    y_true: np.ndarray,
    preds_reg: np.ndarray,
    preds_cls_exp: np.ndarray,
    save_path: Path,
    top_k: int = 4,
) -> None:
    """Visualize the top-k worst-case test predictions for Regressor and Classifier."""
    reg_err = np.abs(preds_reg - y_true)
    cls_err = np.abs(preds_cls_exp - y_true)
    worst_reg = np.argsort(reg_err)[::-1][:top_k]
    worst_cls = np.argsort(cls_err)[::-1][:top_k]

    fig, axes = plt.subplots(2, top_k, figsize=(3.2 * top_k, 6.2))
    for col, idx in enumerate(worst_reg):
        axes[0, col].imshow(images[idx], cmap="gray", vmin=0, vmax=255)
        axes[0, col].set_title(
            f"True: {y_true[idx]:+.2f}°\nReg: {preds_reg[idx]:+.2f}° (|e|={reg_err[idx]:.2f}°)",
            fontsize=9,
        )
        axes[0, col].axis("off")

    for col, idx in enumerate(worst_cls):
        axes[1, col].imshow(images[idx], cmap="gray", vmin=0, vmax=255)
        axes[1, col].set_title(
            f"True: {y_true[idx]:+.2f}°\nCls(E): {preds_cls_exp[idx]:+.2f}° (|e|={cls_err[idx]:.2f}°)",
            fontsize=9,
        )
        axes[1, col].axis("off")

    fig.suptitle(
        "Top Row: Worst NN Regressor Predictions | Bottom Row: Worst NN Classifier (Expected) Predictions",
        fontsize=11,
    )
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_robustness(
    robust_rows: List[dict],
    conditions: List[str],
    methods: List[str],
    save_path: Path,
) -> None:
    """Plot grouped bar chart of MAE across sensor corruption conditions."""
    lookup = {(r["method"], r["condition"]): r["mae_deg"] for r in robust_rows}
    x = np.arange(len(conditions))
    width = 0.80 / len(methods)
    colors = ["#1E40AF", "#EA580C", "#64748B", "#94A3B8", "#0D9488", "#DC2626"]

    fig, ax = plt.subplots(figsize=(12.5, 5.2))
    for idx, (method, color) in enumerate(zip(methods, colors)):
        vals = [lookup[(method, cond)] for cond in conditions]
        offset = (idx - (len(methods) - 1) / 2.0) * width
        bars = ax.bar(x + offset, vals, width=width, label=method, color=color)
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                v * 1.15,
                f"{v:.3f}" if v < 0.05 else f"{v:.2f}",
                ha="center",
                va="bottom",
                fontsize=6.5,
                rotation=90,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(
        [c.replace("_", " ").title() for c in conditions], fontsize=9.5
    )
    ax.set_yscale("log")
    min_val = min(r["mae_deg"] for r in robust_rows if r["mae_deg"] > 0)
    max_val = max(r["mae_deg"] for r in robust_rows)
    ax.set_ylim(max(5e-4, min_val * 0.4), max_val * 4.5)
    ax.set_ylabel("Mean Absolute Error — MAE (degrees, log scale)")
    ax.set_title("Robustness Under Sensor Corruptions (Log Scale, Lower is Better)")
    ax.legend(fontsize=8.2, ncol=3, loc="upper left")
    ax.grid(True, axis="y", which="both", alpha=0.25)

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run clean, multi-seed, and robustness benchmarks on the test split."
    )
    parser.add_argument("--test-dir", type=Path, default=Path("data/raw/test"))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--tables-dir", type=Path, default=Path("results/tables"))
    parser.add_argument("--figures-dir", type=Path, default=Path("results/figures"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 7])
    args = parser.parse_args()

    device = select_device()
    _, test_imgs, y_true = load_test_images(args.test_dir)
    args.tables_dir.mkdir(parents=True, exist_ok=True)
    args.figures_dir.mkdir(parents=True, exist_ok=True)

    print(f"Evaluating on {len(test_imgs)} held-out test images (device={device})...\n")

    # 1. Classical Baselines
    preds_moments, ms_moments = predict_classical_batch(test_imgs, predict_angle_moments)
    preds_rect, ms_rect = predict_classical_batch(test_imgs, predict_angle_min_area_rect)

    summary_rows: List[dict] = []
    plot_preds: Dict[str, np.ndarray] = {
        "Image Moments": preds_moments,
        "cv2.minAreaRect": preds_rect,
    }

    def add_row(name: str, preds: np.ndarray, params: int, ms: float) -> None:
        m = compute_metrics(y_true, preds)
        summary_rows.append(
            {
                "method": name,
                "mae_deg": round(m["mae_deg"], 6),
                "rmse_deg": round(m["rmse_deg"], 6),
                "max_err_deg": round(m["max_err_deg"], 6),
                "within_0_1_pct": round(m["within_0_1_pct"], 2),
                "within_0_5_pct": round(m["within_0_5_pct"], 2),
                "parameters": params,
                "ms_per_image": round(ms, 3),
            }
        )

    add_row("Image Moments (PCA)", preds_moments, 0, ms_moments)
    add_row("cv2.minAreaRect", preds_rect, 0, ms_rect)

    # 2. Primary Clean NN Models (seed 42)
    primary_seed = args.seeds[0]
    cls_clean_path = args.models_dir / f"classifier_seed{primary_seed}.pt"
    reg_clean_path = args.models_dir / f"regressor_seed{primary_seed}.pt"
    cls_robust_path = args.models_dir / "classifier_robust.pt"
    reg_robust_path = args.models_dir / "regressor_robust.pt"

    loaded_models: Dict[str, Tuple[RectangleAngleNet, dict]] = {}

    preds_cls_exp = None
    if cls_clean_path.exists():
        m_cls, ckpt_cls = load_nn_model(cls_clean_path, device)
        loaded_models["cls_clean"] = (m_cls, ckpt_cls)
        out_cls, ms_cls = predict_nn_batch(m_cls, ckpt_cls, test_imgs, device)
        p_cls = count_parameters(m_cls)
        add_row("NN Classifier Clean (Argmax)", out_cls["argmax"], p_cls, ms_cls)
        add_row("NN Classifier Clean (Expected)", out_cls["expected"], p_cls, ms_cls)
        plot_preds["NN Cls (Argmax)"] = out_cls["argmax"]
        plot_preds["NN Cls (Expected)"] = out_cls["expected"]
        preds_cls_exp = out_cls["expected"]

    preds_reg_clean = None
    if reg_clean_path.exists():
        m_reg, ckpt_reg = load_nn_model(reg_clean_path, device)
        loaded_models["reg_clean"] = (m_reg, ckpt_reg)
        out_reg, ms_reg = predict_nn_batch(m_reg, ckpt_reg, test_imgs, device)
        p_reg = count_parameters(m_reg)
        add_row("NN Regressor Clean", out_reg["reg"], p_reg, ms_reg)
        plot_preds["NN Regressor"] = out_reg["reg"]
        preds_reg_clean = out_reg["reg"]

    if cls_robust_path.exists():
        m_cls_r, ckpt_cls_r = load_nn_model(cls_robust_path, device)
        loaded_models["cls_robust"] = (m_cls_r, ckpt_cls_r)
        out_cls_r, ms_cls_r = predict_nn_batch(m_cls_r, ckpt_cls_r, test_imgs, device)
        p_cls_r = count_parameters(m_cls_r)
        add_row("NN Classifier Robust (Expected)", out_cls_r["expected"], p_cls_r, ms_cls_r)
        plot_preds["NN Cls (Robust)"] = out_cls_r["expected"]

    if reg_robust_path.exists():
        m_reg_r, ckpt_reg_r = load_nn_model(reg_robust_path, device)
        loaded_models["reg_robust"] = (m_reg_r, ckpt_reg_r)
        out_reg_r, ms_reg_r = predict_nn_batch(m_reg_r, ckpt_reg_r, test_imgs, device)
        p_reg_r = count_parameters(m_reg_r)
        add_row("NN Regressor Robust", out_reg_r["reg"], p_reg_r, ms_reg_r)
        plot_preds["NN Reg (Robust)"] = out_reg_r["reg"]

    # Print & save main clean benchmark table
    print("=== Clean Held-Out Test Benchmark ===")
    print(
        f"{'Method':<32} | {'MAE':>7} | {'RMSE':>7} | {'MaxErr':>7} | "
        f"{'<=0.1°':>7} | {'<=0.5°':>7} | {'Params':>8} | {'ms/img':>6}"
    )
    print("-" * 102)
    for r in summary_rows:
        print(
            f"{r['method']:<32} | {r['mae_deg']:7.4f} | {r['rmse_deg']:7.4f} | "
            f"{r['max_err_deg']:7.4f} | {r['within_0_1_pct']:6.1f}% | "
            f"{r['within_0_5_pct']:6.1f}% | {r['parameters']:8,d} | {r['ms_per_image']:6.2f}"
        )

    eval_csv = args.tables_dir / "evaluation_summary.csv"
    with open(eval_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    # 3. Multi-Seed Stability Table
    seed_records: Dict[str, List[Dict[str, float]]] = {
        "NN Classifier Clean (Argmax)": [],
        "NN Classifier Clean (Expected)": [],
        "NN Regressor Clean": [],
    }
    for seed in args.seeds:
        c_path = args.models_dir / f"classifier_seed{seed}.pt"
        if c_path.exists():
            m, ck = load_nn_model(c_path, device)
            o, _ = predict_nn_batch(m, ck, test_imgs, device)
            seed_records["NN Classifier Clean (Argmax)"].append(compute_metrics(y_true, o["argmax"]))
            seed_records["NN Classifier Clean (Expected)"].append(compute_metrics(y_true, o["expected"]))
        r_path = args.models_dir / f"regressor_seed{seed}.pt"
        if r_path.exists():
            m, ck = load_nn_model(r_path, device)
            o, _ = predict_nn_batch(m, ck, test_imgs, device)
            seed_records["NN Regressor Clean"].append(compute_metrics(y_true, o["reg"]))

    multi_seed_rows = []
    print("\n=== Multi-Seed Stability (Clean Models) ===")
    for name, metrics_list in seed_records.items():
        if not metrics_list:
            continue
        maes = [m["mae_deg"] for m in metrics_list]
        rmses = [m["rmse_deg"] for m in metrics_list]
        w01 = [m["within_0_1_pct"] for m in metrics_list]
        row = {
            "method": name,
            "num_seeds": len(metrics_list),
            "mae_mean_deg": round(float(np.mean(maes)), 6),
            "mae_std_deg": round(float(np.std(maes)), 6),
            "rmse_mean_deg": round(float(np.mean(rmses)), 6),
            "rmse_std_deg": round(float(np.std(rmses)), 6),
            "within_0_1_mean_pct": round(float(np.mean(w01)), 2),
        }
        multi_seed_rows.append(row)
        print(
            f"{name:<32} (n={row['num_seeds']}) | "
            f"MAE: {row['mae_mean_deg']:.4f}° ± {row['mae_std_deg']:.4f}° | "
            f"RMSE: {row['rmse_mean_deg']:.4f}° ± {row['rmse_std_deg']:.4f}°"
        )

    if multi_seed_rows:
        ms_csv = args.tables_dir / "multi_seed_summary.csv"
        with open(ms_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(multi_seed_rows[0].keys()))
            writer.writeheader()
            writer.writerows(multi_seed_rows)

    # 4. Robustness Stress Test Suite
    conditions = ["clean", "noise", "blur", "noise_blur", "low_contrast"]
    robust_methods: List[str] = ["Image Moments (PCA)", "cv2.minAreaRect"]
    if "cls_clean" in loaded_models:
        robust_methods.append("NN Classifier (Clean)")
    if "reg_clean" in loaded_models:
        robust_methods.append("NN Regressor (Clean)")
    if "cls_robust" in loaded_models:
        robust_methods.append("NN Classifier (Robust)")
    if "reg_robust" in loaded_models:
        robust_methods.append("NN Regressor (Robust)")

    robust_rows: List[dict] = []
    print("\n=== Robustness Stress Test (MAE in degrees) ===")
    header = f"{'Condition':<14} | " + " | ".join(f"{m[:18]:>18}" for m in robust_methods)
    print(header)
    print("-" * len(header))

    for cond in conditions:
        rng = np.random.default_rng(2026)
        corrupted = [apply_test_corruption(img, cond, rng) for img in test_imgs]

        cond_preds: Dict[str, np.ndarray] = {
            "Image Moments (PCA)": predict_classical_batch(corrupted, predict_angle_moments)[0],
            "cv2.minAreaRect": predict_classical_batch(corrupted, predict_angle_min_area_rect)[0],
        }
        if "cls_clean" in loaded_models:
            m, ck = loaded_models["cls_clean"]
            cond_preds["NN Classifier (Clean)"] = predict_nn_batch(m, ck, corrupted, device)[0]["expected"]
        if "reg_clean" in loaded_models:
            m, ck = loaded_models["reg_clean"]
            cond_preds["NN Regressor (Clean)"] = predict_nn_batch(m, ck, corrupted, device)[0]["reg"]
        if "cls_robust" in loaded_models:
            m, ck = loaded_models["cls_robust"]
            cond_preds["NN Classifier (Robust)"] = predict_nn_batch(m, ck, corrupted, device)[0]["expected"]
        if "reg_robust" in loaded_models:
            m, ck = loaded_models["reg_robust"]
            cond_preds["NN Regressor (Robust)"] = predict_nn_batch(m, ck, corrupted, device)[0]["reg"]

        row_str = f"{cond:<14} | "
        vals_str = []
        for method in robust_methods:
            m = compute_metrics(y_true, cond_preds[method])
            robust_rows.append(
                {
                    "condition": cond,
                    "method": method,
                    "mae_deg": round(m["mae_deg"], 6),
                    "rmse_deg": round(m["rmse_deg"], 6),
                    "max_err_deg": round(m["max_err_deg"], 6),
                    "within_0_5_pct": round(m["within_0_5_pct"], 2),
                }
            )
            vals_str.append(f"{m['mae_deg']:17.4f}°")
        print(row_str + " | ".join(vals_str))

    rob_csv = args.tables_dir / "robustness_summary.csv"
    with open(rob_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(robust_rows[0].keys()))
        writer.writeheader()
        writer.writerows(robust_rows)

    # 5. Generate Publication-Quality Figures
    plot_pred_vs_true(y_true, plot_preds, args.figures_dir / "comparison_pred_vs_true.png")
    plot_residuals(y_true, plot_preds, args.figures_dir / "comparison_residuals.png")
    plot_error_summary(y_true, plot_preds, args.figures_dir / "comparison_error_summary.png")
    plot_robustness(
        robust_rows,
        conditions,
        robust_methods,
        args.figures_dir / "robustness_comparison.png",
    )
    if preds_reg_clean is not None and preds_cls_exp is not None:
        plot_worst_cases(
            test_imgs,
            y_true,
            preds_reg_clean,
            preds_cls_exp,
            args.figures_dir / "worst_case_failures.png",
        )

    print(f"\nTables saved to '{args.tables_dir}/'.")
    print(f"Figures saved to '{args.figures_dir}/'.")


if __name__ == "__main__":
    main()
